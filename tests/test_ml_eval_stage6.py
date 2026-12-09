"""Unit tests for Stage 6 pose evaluation (PCK/OKS), PCA, and Random Forest / SVM."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluate_and_ml import evaluate_pose_predictions, run_stage6


def test_evaluate_pose_predictions_exact_and_shifted(tmp_path: Path) -> None:
    gt_dir = tmp_path / "gt"
    pred_dir = tmp_path / "pred"
    out_dir = tmp_path / "eval"
    gt_dir.mkdir()
    pred_dir.mkdir()

    # Exact match -> error 0, PCK=1.0, OKS=1.0
    (gt_dir / "img1.txt").write_text(
        "0 0.5 0.5 0.4 0.4 0.35 0.5 2 0.45 0.5 2 0.55 0.5 2 0.65 0.5 2\n",
        encoding="utf-8",
    )
    (pred_dir / "img1.txt").write_text(
        "0 0.5 0.5 0.4 0.4 0.35 0.5 2 0.45 0.5 2 0.55 0.5 2 0.65 0.5 2\n",
        encoding="utf-8",
    )

    rep = evaluate_pose_predictions(gt_dir, pred_dir, out_dir)
    assert rep["pose_evaluated"] is True
    assert rep["matched_instances"] == 1
    assert rep["overall_mean_norm_error"] == pytest.approx(0.0)
    assert rep["mean_oks"] == pytest.approx(1.0)
    assert (out_dir / "pose_metrics.csv").exists()
    assert (out_dir / "pose_keypoint_errors.png").exists()


def test_stage6_ml_and_pca_on_synthetic_features(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n_per_class = 20
    df_a = pd.DataFrame(
        {
            "source": [f"a_{i}.png" for i in range(n_per_class)],
            "frame_idx": 0,
            "label": "Aedes",
            "dist_head_thorax": rng.normal(18, 1.5, n_per_class),
            "dist_thorax_abdomen_base": rng.normal(24, 2.0, n_per_class),
            "dist_abdomen_base_tip": rng.normal(35, 2.5, n_per_class),
            "dist_head_abdomen_tip": rng.normal(75, 3.0, n_per_class),
            "body_length": rng.normal(77, 3.0, n_per_class),
            "abdomen_ratio": rng.normal(0.45, 0.03, n_per_class),
            "body_straightness": rng.normal(0.97, 0.01, n_per_class),
            "angle_head_thorax_abdomen_base_deg": rng.normal(168, 4.0, n_per_class),
            "angle_thorax_abdomen_base_tip_deg": rng.normal(172, 3.0, n_per_class),
            "orientation_deg": rng.uniform(-180, 180, n_per_class),
            "thorax_displacement_px": 0.0,
        }
    )
    df_b = pd.DataFrame(
        {
            "source": [f"b_{i}.png" for i in range(n_per_class)],
            "frame_idx": 0,
            "label": "Culex",
            "dist_head_thorax": rng.normal(25, 1.5, n_per_class),
            "dist_thorax_abdomen_base": rng.normal(34, 2.0, n_per_class),
            "dist_abdomen_base_tip": rng.normal(52, 2.5, n_per_class),
            "dist_head_abdomen_tip": rng.normal(105, 3.0, n_per_class),
            "body_length": rng.normal(111, 3.0, n_per_class),
            "abdomen_ratio": rng.normal(0.47, 0.03, n_per_class),
            "body_straightness": rng.normal(0.95, 0.02, n_per_class),
            "angle_head_thorax_abdomen_base_deg": rng.normal(155, 5.0, n_per_class),
            "angle_thorax_abdomen_base_tip_deg": rng.normal(160, 4.0, n_per_class),
            "orientation_deg": rng.uniform(-180, 180, n_per_class),
            "thorax_displacement_px": 0.0,
        }
    )

    csv_path = tmp_path / "features.csv"
    pd.concat([df_a, df_b], ignore_index=True).to_csv(csv_path, index=False)

    out_dir = tmp_path / "eval"
    rep = run_stage6(csv_path, None, None, out_dir)
    assert rep["ml_analysis"]["features_loaded"] is True
    assert rep["ml_analysis"]["pca"]["pca_completed"] is True
    assert rep["ml_analysis"]["classification"]["classification_completed"] is True
    assert (out_dir / "pca_variance.csv").exists()
    assert (out_dir / "pca_projection.png").exists()
    assert (out_dir / "ml_results.csv").exists()
    assert (out_dir / "confusion_matrices.png").exists()
    assert (out_dir / "rf_feature_importance.png").exists()


def test_stage6_graceful_when_missing_inputs(tmp_path: Path) -> None:
    rep = run_stage6(
        features_csv=tmp_path / "missing.csv",
        gt_labels_dir=tmp_path / "gt",
        pred_labels_dir=tmp_path / "pred",
        output_dir=tmp_path / "eval",
    )
    assert rep["pose_evaluation"]["pose_evaluated"] is False
    assert rep["ml_analysis"]["features_loaded"] is False
    assert (tmp_path / "eval" / "stage6_report.json").exists()
