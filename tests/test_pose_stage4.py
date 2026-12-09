"""Unit tests for Stage 4 pose dataset preparation, plotting, and DLC checks."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from src.prepare_pose_dataset import build_yolo_pose_dataset
from src.setup_deeplabcut import check_deeplabcut_support
from src.train_yolo_pose import plot_training_curves, save_prediction_grid


def test_build_yolo_pose_dataset_80_20_split(tmp_path: Path) -> None:
    img_dir = tmp_path / "data"
    lbl_dir = tmp_path / "labels"
    out_dir = tmp_path / "yolo_ds"
    img_dir.mkdir()
    lbl_dir.mkdir()

    for i in range(10):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        cv2.imwrite(str(img_dir / f"m_{i}.png"), img)
        (lbl_dir / f"m_{i}.txt").write_text(
            "0 0.5 0.5 0.5 0.5 0.2 0.5 2 0.4 0.5 2 0.6 0.5 2 0.8 0.5 2\n",
            encoding="utf-8",
        )

    rep = build_yolo_pose_dataset(img_dir, lbl_dir, out_dir, train_ratio=0.8, seed=42)
    assert rep["ready_for_training"] is True
    assert rep["paired_count"] == 10
    assert rep["train_count"] == 8
    assert rep["val_count"] == 2

    ds_yaml = yaml.safe_load((out_dir / "dataset.yaml").read_text(encoding="utf-8"))
    assert ds_yaml["kpt_shape"] == [4, 3]
    assert ds_yaml["flip_idx"] == [0, 1, 2, 3]
    assert ds_yaml["names"] == {0: "mosquito"}


def test_build_yolo_pose_dataset_empty(tmp_path: Path) -> None:
    rep = build_yolo_pose_dataset(tmp_path / "data", tmp_path / "labels", tmp_path / "out")
    assert rep["ready_for_training"] is False
    assert rep["paired_count"] == 0


def test_plot_training_curves_and_grid(tmp_path: Path) -> None:
    csv_path = tmp_path / "results.csv"
    pd.DataFrame(
        {
            "epoch": [1, 2, 3],
            "train/box_loss": [1.2, 0.9, 0.7],
            "train/pose_loss": [2.0, 1.5, 1.1],
            "val/box_loss": [1.3, 1.0, 0.8],
            "val/pose_loss": [2.1, 1.6, 1.2],
            "metrics/mAP50(B)": [0.3, 0.6, 0.8],
            "metrics/mAP50(P)": [0.2, 0.5, 0.75],
        }
    ).to_csv(csv_path, index=False)

    curves = tmp_path / "curves.png"
    assert plot_training_curves(csv_path, curves) is True
    assert curves.exists()

    pred_img = tmp_path / "pred_0.png"
    cv2.imwrite(str(pred_img), np.zeros((64, 64, 3), dtype=np.uint8))
    grid = tmp_path / "grid.png"
    assert save_prediction_grid([pred_img], grid) is True
    assert grid.exists()


def test_check_deeplabcut_support_missing_inputs(tmp_path: Path) -> None:
    status = check_deeplabcut_support(tmp_path / "missing.csv", tmp_path / "images")
    assert status["supported"] is False
    assert len(status["reasons"]) >= 2
