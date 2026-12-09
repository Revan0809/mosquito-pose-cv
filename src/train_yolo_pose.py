"""Stage 4b: Train Ultralytics YOLO Pose (local CPU/GPU or Colab/Kaggle GPU).

Logs training metrics, generates training curve plots (`training_curves.png`),
and saves sample validation predictions (`val_predictions/` and `val_predictions_grid.png`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import yaml

SKELETON_EDGES = [(0, 1), (1, 2), (2, 3)]
KEYPOINT_NAMES = ["Head Center", "Thorax Center", "Abdomen Base", "Abdomen Tip"]


def resolve_device(requested: str = "auto") -> str:
    """Select GPU (`0`) automatically on Colab/Kaggle/CUDA machines, else `cpu`."""
    if requested != "auto":
        return requested
    return "0" if torch.cuda.is_available() else "cpu"


def plot_training_curves(results_csv: Path, output_path: Path) -> bool:
    """Plot box/pose losses and mAP metrics from Ultralytics `results.csv`."""
    if not results_csv.exists():
        return False

    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    if df.empty or "epoch" not in df.columns:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Losses
    ax_loss = axes[0]
    for col in ("train/box_loss", "train/pose_loss", "val/box_loss", "val/pose_loss"):
        if col in df.columns:
            ax_loss.plot(df["epoch"], df[col], label=col)
    ax_loss.set_title("Training & Validation Losses")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=8)

    # Metrics
    ax_map = axes[1]
    for col in (
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
        "metrics/mAP50(P)",
        "metrics/mAP50-95(P)",
    ):
        if col in df.columns:
            ax_map.plot(df["epoch"], df[col], label=col)
    ax_map.set_title("Validation mAP Curves (Box & Pose)")
    ax_map.set_xlabel("Epoch")
    ax_map.set_ylabel("Score")
    ax_map.set_ylim(0, 1.05)
    ax_map.grid(True, alpha=0.3)
    ax_map.legend(fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return True


def save_prediction_grid(pred_images: list[Path], output_path: Path, max_samples: int = 9) -> bool:
    """Assemble up to 9 validation prediction images into a 3x3 grid."""
    selected = pred_images[:max_samples]
    if not selected:
        return False

    cols = 3
    rows = (len(selected) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.5 * rows))
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if idx >= len(selected):
            continue
        img = cv2.imread(str(selected[idx]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(selected[idx].name, fontsize=9)

    fig.suptitle("YOLO Pose Validation Predictions", fontsize=13)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return True


def train_yolo_pose(
    data_yaml: Path,
    model_weights: str = "yolo11n-pose.pt",
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "auto",
    workers: int = 2,
    seed: int = 42,
    project_dir: Path = Path("outputs/pose_training"),
    run_name: str = "yolo_pose",
) -> dict[str, Any]:
    """Train YOLO Pose, evaluate on validation split, and save curves + predictions."""
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found: {data_yaml}. Run src/prepare_pose_dataset.py first."
        )

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is not installed in this environment. Install it with `pip install ultralytics` "
            "or run `notebooks/train_yolo_pose_colab_kaggle.ipynb` on Colab/Kaggle."
        ) from exc

    resolved_device = resolve_device(device)
    project_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(model_weights)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=resolved_device,
        workers=workers,
        seed=seed,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        plots=True,
    )

    run_dir = project_dir / run_name
    best_weights = run_dir / "weights" / "best.pt"
    eval_model = YOLO(str(best_weights)) if best_weights.exists() else model

    val_results = eval_model.val(data=str(data_yaml), imgsz=imgsz, device=resolved_device)

    # Extract actual validation metrics from Ultralytics results_dict
    metrics_dict = getattr(val_results, "results_dict", {}) or {}
    clean_metrics = {str(k): float(v) for k, v in metrics_dict.items()}

    # Plot training curves
    curves_path = run_dir / "training_curves.png"
    curves_saved = plot_training_curves(run_dir / "results.csv", curves_path)

    # Run sample predictions on validation images
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    dataset_root = Path(cfg["path"])
    val_img_dir = dataset_root / cfg["val"]
    val_preds_dir = run_dir / "val_predictions"
    val_preds_dir.mkdir(parents=True, exist_ok=True)
    val_pred_labels_dir = run_dir / "val_pred_labels"
    val_pred_labels_dir.mkdir(parents=True, exist_ok=True)

    saved_pred_paths: list[Path] = []
    if val_img_dir.exists():
        all_val_images = sorted(
            p for p in val_img_dir.glob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        )
        if all_val_images:
            preds = eval_model.predict(
                source=[str(p) for p in all_val_images],
                imgsz=imgsz,
                device=resolved_device,
                save=False,
                verbose=False,
            )
            for idx, (img_path, res) in enumerate(zip(all_val_images, preds)):
                res.save_txt(str(val_pred_labels_dir / f"{img_path.stem}.txt"))
                if idx < 12:
                    plotted = res.plot()
                    out_file = val_preds_dir / img_path.name
                    cv2.imwrite(str(out_file), plotted)
                    saved_pred_paths.append(out_file)

    grid_path = run_dir / "val_predictions_grid.png"
    grid_saved = save_prediction_grid(saved_pred_paths, grid_path)

    summary = {
        "data_yaml": str(data_yaml),
        "model_weights": model_weights,
        "device": resolved_device,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "best_weights": str(best_weights) if best_weights.exists() else None,
        "metrics": clean_metrics,
        "training_curves_saved": curves_saved,
        "training_curves_path": str(curves_path) if curves_saved else None,
        "val_predictions_count": len(saved_pred_paths),
        "val_predictions_grid_path": str(grid_path) if grid_saved else None,
    }
    (run_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Ultralytics YOLO Pose on mosquito keypoints.")
    parser.add_argument("--data", type=Path, default=Path("outputs/yolo_pose_dataset/dataset.yaml"))
    parser.add_argument("--model", type=str, default="yolo11n-pose.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or GPU index '0'.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=Path, default=Path("outputs/pose_training"))
    parser.add_argument("--name", type=str, default="yolo_pose")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = train_yolo_pose(
        data_yaml=args.data,
        model_weights=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        project_dir=args.project,
        run_name=args.name,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
