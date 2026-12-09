"""Stage 4c: Optional DeepLabCut setup & eligibility check for pose comparison.

Checks whether `deeplabcut` is installed and whether `CollectedData_<scorer>.csv` +
images exist and are suitable for single-animal DeepLabCut training.
If supported and `--run-train` is passed, initializes a DLC project under
`outputs/deeplabcut_project/` and executes dataset creation + training + evaluation.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
from pathlib import Path
from typing import Any

import yaml

KEYPOINTS = ["Head Center", "Thorax Center", "Abdomen Base", "Abdomen Tip"]
SKELETON = [
    ["Head Center", "Thorax Center"],
    ["Thorax Center", "Abdomen Base"],
    ["Abdomen Base", "Abdomen Tip"],
]


def check_deeplabcut_support(
    dlc_csv: Path,
    images_dir: Path,
    validation_report: Path | None = None,
) -> dict[str, Any]:
    """Evaluate whether DeepLabCut comparison can run in this environment."""
    dlc_installed = importlib.util.find_spec("deeplabcut") is not None
    csv_exists = dlc_csv.exists()
    images_exist = images_dir.exists() and any(images_dir.rglob("*.[jp][pn]*"))

    multi_instance_images: list[str] = []
    if validation_report is not None and validation_report.exists():
        rep = json.loads(validation_report.read_text(encoding="utf-8"))
        multi_instance_images = rep.get("issues", {}).get("multi_instance_dlc_warnings", [])

    reasons: list[str] = []
    if not dlc_installed:
        reasons.append("`deeplabcut` package is not installed in the current Python environment.")
    if not csv_exists:
        reasons.append(f"DeepLabCut label CSV not found at `{dlc_csv}`.")
    if not images_exist:
        reasons.append(f"No images found in `{images_dir}`.")
    if multi_instance_images:
        reasons.append(
            f"{len(multi_instance_images)} image(s) contain multiple mosquitoes; single-animal DLC only uses 1 instance per image (use multianimalproject=true for multi-mosquito frames)."
        )

    supported = dlc_installed and csv_exists and images_exist
    return {
        "deeplabcut_installed": dlc_installed,
        "dlc_csv_exists": csv_exists,
        "images_exist": images_exist,
        "multi_instance_warning_count": len(multi_instance_images),
        "supported": supported,
        "reasons": reasons,
    }


def prepare_dlc_project(
    dlc_csv: Path,
    images_dir: Path,
    project_dir: Path,
    scorer: str = "annotator",
    dlc_folder: str = "mosquito",
    train_fraction: float = 0.8,
) -> Path:
    """Create a standalone DeepLabCut project layout from converted Stage 3 CSV + images."""
    labeled_dir = project_dir / "labeled-data" / dlc_folder
    labeled_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "dlc-models").mkdir(parents=True, exist_ok=True)
    (project_dir / "training-datasets").mkdir(parents=True, exist_ok=True)

    shutil.copy2(dlc_csv, labeled_dir / f"CollectedData_{scorer}.csv")

    for img_path in images_dir.rglob("*"):
        if img_path.is_file() and img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            shutil.copy2(img_path, labeled_dir / img_path.name)

    cfg = {
        "Task": "mosquito_pose",
        "scorer": scorer,
        "multianimalproject": False,
        "identity": False,
        "project_path": str(project_dir.resolve()),
        "TrainingFraction": [train_fraction],
        "iteration": 0,
        "default_net_type": "resnet_50",
        "default_augmenter": "default",
        "snapshotindex": -1,
        "batch_size": 8,
        "bodyparts": KEYPOINTS,
        "skeleton": SKELETON,
        "skeleton_color": "yellow",
        "pcutoff": 0.6,
        "dotsize": 6,
        "alphavalue": 0.7,
        "colormap": "rainbow",
        "video_sets": {},
    }
    config_path = project_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return config_path


def run_dlc_comparison(config_path: Path, maxiters: int = 5000) -> None:
    """Create DLC training dataset, train, and evaluate (requires `deeplabcut`)."""
    import deeplabcut  # type: ignore

    deeplabcut.convertcsv2h5(str(config_path), userfeedback=False)
    deeplabcut.create_training_dataset(str(config_path))
    deeplabcut.train_network(str(config_path), maxiters=maxiters, displayiters=500, saveiters=1000)
    deeplabcut.evaluate_network(str(config_path), plotting=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check/setup optional DeepLabCut pose comparison.")
    parser.add_argument("--dlc-csv", type=Path, default=Path("outputs/annotations/deeplabcut/CollectedData_annotator.csv"))
    parser.add_argument("--images-dir", type=Path, default=Path("data"))
    parser.add_argument("--validation-report", type=Path, default=Path("outputs/annotations/validation_report.json"))
    parser.add_argument("--project-dir", type=Path, default=Path("outputs/deeplabcut_project"))
    parser.add_argument("--scorer", type=str, default="annotator")
    parser.add_argument("--dlc-folder", type=str, default="mosquito")
    parser.add_argument("--setup-only", action="store_true", help="Prepare DLC project folder even if package is missing.")
    parser.add_argument("--run-train", action="store_true", help="Run DLC training & evaluation if supported.")
    parser.add_argument("--maxiters", type=int, default=5000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    status = check_deeplabcut_support(args.dlc_csv, args.images_dir, args.validation_report)

    if (status["dlc_csv_exists"] and status["images_exist"]) and (args.setup_only or args.run_train):
        cfg_path = prepare_dlc_project(
            dlc_csv=args.dlc_csv,
            images_dir=args.images_dir,
            project_dir=args.project_dir,
            scorer=args.scorer,
            dlc_folder=args.dlc_folder,
        )
        status["prepared_config"] = str(cfg_path)
        if args.run_train and status["supported"]:
            run_dlc_comparison(cfg_path, maxiters=args.maxiters)

    args.project_dir.mkdir(parents=True, exist_ok=True)
    (args.project_dir / "dlc_support_report.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
