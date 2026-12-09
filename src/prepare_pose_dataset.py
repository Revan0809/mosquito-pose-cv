"""Stage 4a: Create deterministic 80/20 train/val split and YOLO Pose dataset.yaml.

Reads images from `--images-dir` and YOLO Pose `.txt` labels from `--labels-dir`
(without modifying originals) and writes a ready-to-train Ultralytics Pose dataset
under `--output-dir` (default: `outputs/yolo_pose_dataset`).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_KEYPOINTS = ["Head Center", "Thorax Center", "Abdomen Base", "Abdomen Tip"]


def find_paired_samples(images_dir: Path, labels_dir: Path) -> tuple[list[tuple[Path, Path]], list[str]]:
    """Pair each image with its matching `<stem>.txt` YOLO Pose label."""
    if not images_dir.exists() or not labels_dir.exists():
        return [], []

    labels_by_stem = {p.stem: p for p in labels_dir.glob("*.txt")}
    paired: list[tuple[Path, Path]] = []
    unpaired_images: list[str] = []

    for img_path in sorted(images_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label_path = labels_by_stem.get(img_path.stem)
        if label_path is None:
            unpaired_images.append(str(img_path))
        else:
            paired.append((img_path, label_path))

    return paired, unpaired_images


def load_class_names(classes_file: Path | None) -> dict[int, str]:
    """Load class names from `classes.txt`, defaulting to `{0: 'mosquito'}`."""
    if classes_file is not None and classes_file.exists():
        lines = [line.strip() for line in classes_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        if lines:
            return {idx: name for idx, name in enumerate(lines)}
    return {0: "mosquito"}


def build_yolo_pose_dataset(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.8,
    seed: int = 42,
    classes_file: Path | None = None,
) -> dict[str, Any]:
    """Create 80/20 split folders and `dataset.yaml` for Ultralytics YOLO Pose."""
    paired, unpaired_images = find_paired_samples(images_dir, labels_dir)

    if len(paired) == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "ready_for_training": False,
            "reason": "No paired image/label samples found. Add images to data/ and run Stage 3 conversion first.",
            "paired_count": 0,
            "unpaired_images_count": len(unpaired_images),
            "train_count": 0,
            "val_count": 0,
            "dataset_yaml": None,
        }
        (output_dir / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    if len(paired) < 2:
        raise ValueError(
            f"Need at least 2 paired annotated images for an 80/20 train/val split, found {len(paired)}."
        )

    rng = random.Random(seed)
    shuffled = list(paired)
    rng.shuffle(shuffled)

    val_count = max(1, int(round(len(shuffled) * (1.0 - train_ratio))))
    if val_count >= len(shuffled):
        val_count = 1
    train_count = len(shuffled) - val_count

    train_samples = shuffled[:train_count]
    val_samples = shuffled[train_count:]

    for split_name, samples in (("train", train_samples), ("val", val_samples)):
        img_out = output_dir / "images" / split_name
        lbl_out = output_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        # Clear stale files from previous runs inside output_dir only
        for old_file in list(img_out.glob("*")) + list(lbl_out.glob("*")):
            if old_file.is_file():
                old_file.unlink()

        for img_path, lbl_path in samples:
            shutil.copy2(img_path, img_out / img_path.name)
            shutil.copy2(lbl_path, lbl_out / lbl_path.name)

    names = load_class_names(classes_file)
    yaml_payload = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "kpt_shape": [len(DEFAULT_KEYPOINTS), 3],
        "flip_idx": [0, 1, 2, 3],
        "names": names,
    }
    yaml_path = output_dir / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")

    report = {
        "ready_for_training": True,
        "seed": seed,
        "train_ratio": train_ratio,
        "paired_count": len(paired),
        "unpaired_images_count": len(unpaired_images),
        "train_count": len(train_samples),
        "val_count": len(val_samples),
        "train_files": [p[0].name for p in train_samples],
        "val_files": [p[0].name for p in val_samples],
        "dataset_yaml": str(yaml_path),
    }
    (output_dir / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare 80/20 train/val YOLO Pose dataset.")
    parser.add_argument("--images-dir", type=Path, default=Path("data"))
    parser.add_argument("--labels-dir", type=Path, default=Path("outputs/annotations/yolo/labels"))
    parser.add_argument("--classes-file", type=Path, default=Path("outputs/annotations/yolo/classes.txt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/yolo_pose_dataset"))
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_yolo_pose_dataset(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        seed=args.seed,
        classes_file=args.classes_file,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
