"""Stage 6: Pose evaluation (PCK / OKS / Keypoint Error), PCA, and ML classifiers.

Evaluates:
1. Pose predictions vs. YOLO Pose ground-truth labels:
   - Mean Euclidean pixel & normalized error per keypoint
   - PCK (Percentage of Correct Keypoints) at configurable thresholds
   - OKS (Object Keypoint Similarity)
2. Feature-based ML analysis on extracted geometric CSV features:
   - PCA (2D projection + explained variance table)
   - Random Forest & SVM classifiers (Accuracy, Macro F1, Weighted F1, confusion matrices)

Saves results tables (CSV/JSON) and plots (PNG) under `outputs/evaluation/`.
If real annotations/features are not present yet, reports the gap clearly without
inventing numbers.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

KEYPOINTS = ["Head Center", "Thorax Center", "Abdomen Base", "Abdomen Tip"]
DEFAULT_FEATURE_COLS = [
    "dist_head_thorax",
    "dist_thorax_abdomen_base",
    "dist_abdomen_base_tip",
    "dist_head_abdomen_tip",
    "body_length",
    "abdomen_ratio",
    "body_straightness",
    "angle_head_thorax_abdomen_base_deg",
    "angle_thorax_abdomen_base_tip_deg",
    "orientation_deg",
    "thorax_displacement_px",
]


def _parse_yolo_pose_line(line: str, num_kpts: int = 4) -> dict[str, Any] | None:
    """Parse one YOLO Pose label/prediction line into normalized bbox + keypoints."""
    parts = line.strip().split()
    expected_min = 5 + num_kpts * 3
    if len(parts) < expected_min:
        return None
    cx, cy, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
    kpts: list[tuple[float, float, int]] = []
    for i in range(num_kpts):
        base = 5 + i * 3
        kpts.append((float(parts[base]), float(parts[base + 1]), int(float(parts[base + 2]))))
    return {"bbox": (cx, cy, w, h), "kpts": kpts}


def evaluate_pose_predictions(
    gt_labels_dir: Path,
    pred_labels_dir: Path,
    output_dir: Path,
    pck_thresholds: tuple[float, ...] = (0.05, 0.10, 0.20),
    oks_sigma: float = 0.05,
) -> dict[str, Any]:
    """Compute Keypoint Error, PCK@thresholds, and OKS between YOLO GT and prediction `.txt` files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if not gt_labels_dir.exists() or not pred_labels_dir.exists():
        return {
            "pose_evaluated": False,
            "reason": f"Missing GT ({gt_labels_dir}) or prediction ({pred_labels_dir}) labels directory.",
        }

    gt_files = sorted(gt_labels_dir.glob("*.txt"))
    if not gt_files:
        return {
            "pose_evaluated": False,
            "reason": f"No ground-truth .txt label files found in {gt_labels_dir}.",
        }

    per_kp_norm_errors: dict[str, list[float]] = {kp: [] for kp in KEYPOINTS}
    oks_scores: list[float] = []
    matched_instances = 0

    for gt_path in gt_files:
        pred_path = pred_labels_dir / gt_path.name
        if not pred_path.exists():
            continue

        gt_lines = [ln for ln in gt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        pred_lines = [ln for ln in pred_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

        for gt_ln, pred_ln in zip(gt_lines, pred_lines):
            gt_parsed = _parse_yolo_pose_line(gt_ln)
            pred_parsed = _parse_yolo_pose_line(pred_ln)
            if gt_parsed is None or pred_parsed is None:
                continue

            matched_instances += 1
            _, _, bw, bh = gt_parsed["bbox"]
            diag = max(1e-6, math.hypot(bw, bh))
            scale_area = max(1e-8, bw * bh)

            oks_num = 0.0
            oks_den = 0

            for idx, kp_name in enumerate(KEYPOINTS):
                gx, gy, gv = gt_parsed["kpts"][idx]
                px, py, _ = pred_parsed["kpts"][idx]
                if gv <= 0:
                    continue

                dist = math.hypot(px - gx, py - gy)
                norm_err = dist / diag
                per_kp_norm_errors[kp_name].append(norm_err)

                oks_num += math.exp(-(dist ** 2) / (2.0 * scale_area * (oks_sigma ** 2)))
                oks_den += 1

            if oks_den > 0:
                oks_scores.append(oks_num / oks_den)

    if matched_instances == 0:
        return {
            "pose_evaluated": False,
            "reason": "No matching GT and prediction pose instances found.",
        }

    rows: list[dict[str, Any]] = []
    all_errors: list[float] = []
    for kp_name in KEYPOINTS:
        errs = np.array(per_kp_norm_errors[kp_name], dtype=float)
        all_errors.extend(per_kp_norm_errors[kp_name])
        row: dict[str, Any] = {
            "keypoint": kp_name,
            "count": int(len(errs)),
            "mean_norm_error": float(np.mean(errs)) if len(errs) else np.nan,
            "median_norm_error": float(np.median(errs)) if len(errs) else np.nan,
        }
        for thr in pck_thresholds:
            row[f"PCK@{thr:.2f}"] = float(np.mean(errs <= thr)) if len(errs) else np.nan
        rows.append(row)

    all_arr = np.array(all_errors, dtype=float)
    overall_row: dict[str, Any] = {
        "keypoint": "OVERALL",
        "count": int(len(all_arr)),
        "mean_norm_error": float(np.mean(all_arr)) if len(all_arr) else np.nan,
        "median_norm_error": float(np.median(all_arr)) if len(all_arr) else np.nan,
    }
    for thr in pck_thresholds:
        overall_row[f"PCK@{thr:.2f}"] = float(np.mean(all_arr <= thr)) if len(all_arr) else np.nan
    rows.append(overall_row)

    df_pose = pd.DataFrame(rows)
    csv_path = output_dir / "pose_metrics.csv"
    df_pose.to_csv(csv_path, index=False)

    # Plot per-keypoint mean normalized error & PCK@0.10
    kp_df = df_pose[df_pose["keypoint"] != "OVERALL"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(kp_df["keypoint"], kp_df["mean_norm_error"], color="#4c72b0")
    axes[0].set_title("Mean Normalized Keypoint Error (lower is better)")
    axes[0].set_ylabel("Error / BBox Diagonal")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(axis="y", alpha=0.3)

    pck_col = f"PCK@{pck_thresholds[min(1, len(pck_thresholds) - 1)]:.2f}"
    axes[1].bar(kp_df["keypoint"], kp_df[pck_col], color="#55a868")
    axes[1].set_title(f"{pck_col} per Keypoint (higher is better)")
    axes[1].set_ylim(0, 1.05)
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    plot_path = output_dir / "pose_keypoint_errors.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    return {
        "pose_evaluated": True,
        "matched_instances": matched_instances,
        "mean_oks": float(np.mean(oks_scores)) if oks_scores else None,
        "overall_mean_norm_error": overall_row["mean_norm_error"],
        "pose_metrics_csv": str(csv_path),
        "pose_plot": str(plot_path),
    }


def _select_feature_columns(df: pd.DataFrame, target_col: str) -> list[str]:
    """Select geometric feature columns present in `df`."""
    cols = [c for c in DEFAULT_FEATURE_COLS if c in df.columns]
    if cols:
        return cols
    excluded = {"source", "frame_idx", target_col}
    return [
        c for c in df.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(df[c])
    ]


def run_pca_analysis(
    X: np.ndarray,
    y: pd.Series | None,
    output_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Standardize features, run 2D PCA, and save variance table + scatter plot."""
    n_components = min(2, X.shape[0], X.shape[1])
    if n_components < 2:
        return {
            "pca_completed": False,
            "reason": f"Need at least 2 samples and 2 features for 2D PCA (got shape {X.shape}).",
        }

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=seed)
    X_pca = pca.fit_transform(X_scaled)

    var_df = pd.DataFrame(
        {
            "component": ["PC1", "PC2"],
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_variance_ratio": np.cumsum(pca.explained_variance_ratio_),
        }
    )
    var_csv = output_dir / "pca_variance.csv"
    var_df.to_csv(var_csv, index=False)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    if y is not None and y.nunique(dropna=True) >= 1:
        for cls_val in sorted(y.dropna().unique(), key=str):
            mask = (y == cls_val).to_numpy()
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], label=str(cls_val), alpha=0.8, s=45)
        ax.legend(title="Class")
    else:
        ax.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.8, s=45, color="#4c72b0")

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% var)")
    ax.set_title("PCA Projection of Mosquito Geometric Features")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plot_path = output_dir / "pca_projection.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    return {
        "pca_completed": True,
        "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "pca_variance_csv": str(var_csv),
        "pca_plot": str(plot_path),
    }


def run_classifiers(
    X: np.ndarray,
    y: pd.Series,
    feature_names: list[str],
    output_dir: Path,
    seed: int = 42,
    test_size: float = 0.2,
) -> dict[str, Any]:
    """Train & evaluate Random Forest and SVM (RBF) on labeled geometric features."""
    class_counts = y.value_counts()
    if len(class_counts) < 2:
        return {
            "classification_completed": False,
            "reason": f"Need at least 2 distinct classes in target column, found {len(class_counts)}.",
        }
    if int(class_counts.min()) < 2 or len(y) < 10:
        return {
            "classification_completed": False,
            "reason": (
                f"Dataset too small for stratified train/test split "
                f"(total={len(y)}, min_class_count={int(class_counts.min())})."
            ),
        }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=seed, class_weight="balanced"
        ),
        "SVM_RBF": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("svm", SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=seed)),
            ]
        ),
    }

    labels_sorted = sorted(y.unique(), key=str)
    results_rows: list[dict[str, Any]] = []
    detailed_reports: dict[str, Any] = {}

    fig_cm, axes_cm = plt.subplots(1, 2, figsize=(11, 4.5))
    rf_model: RandomForestClassifier | None = None

    for idx, (name, clf) in enumerate(models.items()):
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

        results_rows.append(
            {
                "model": name,
                "train_samples": int(len(X_train)),
                "test_samples": int(len(X_test)),
                "accuracy": round(acc, 4),
                "f1_macro": round(f1_macro, 4),
                "f1_weighted": round(f1_weighted, 4),
            }
        )
        detailed_reports[name] = classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        )

        cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels_sorted)
        disp.plot(ax=axes_cm[idx], colorbar=False, xticks_rotation=25)
        axes_cm[idx].set_title(f"{name} (Acc={acc:.3f}, F1={f1_macro:.3f})")

        if name == "RandomForest":
            rf_model = clf

    fig_cm.tight_layout()
    cm_path = output_dir / "confusion_matrices.png"
    fig_cm.savefig(cm_path, dpi=150)
    plt.close(fig_cm)

    df_results = pd.DataFrame(results_rows)
    results_csv = output_dir / "ml_results.csv"
    df_results.to_csv(results_csv, index=False)

    rf_plot_path: Path | None = None
    if rf_model is not None:
        importances = rf_model.feature_importances_
        order = np.argsort(importances)
        fig_imp, ax_imp = plt.subplots(figsize=(8, max(4, 0.35 * len(feature_names))))
        ax_imp.barh(np.array(feature_names)[order], importances[order], color="#4c72b0")
        ax_imp.set_title("Random Forest Feature Importances")
        ax_imp.set_xlabel("Importance")
        ax_imp.grid(axis="x", alpha=0.3)
        fig_imp.tight_layout()
        rf_plot_path = output_dir / "rf_feature_importance.png"
        fig_imp.savefig(rf_plot_path, dpi=150)
        plt.close(fig_imp)

    return {
        "classification_completed": True,
        "results": results_rows,
        "ml_results_csv": str(results_csv),
        "confusion_matrices_plot": str(cm_path),
        "rf_feature_importance_plot": str(rf_plot_path) if rf_plot_path else None,
        "classification_reports": detailed_reports,
    }


def run_stage6(
    features_csv: Path | None,
    gt_labels_dir: Path | None,
    pred_labels_dir: Path | None,
    output_dir: Path,
    target_col: str = "label",
    seed: int = 42,
) -> dict[str, Any]:
    """Run Stage 6 pose evaluation, PCA, and Random Forest / SVM evaluation."""
    output_dir.mkdir(parents=True, exist_ok=True)

    pose_summary = (
        evaluate_pose_predictions(gt_labels_dir, pred_labels_dir, output_dir)
        if gt_labels_dir and pred_labels_dir
        else {"pose_evaluated": False, "reason": "GT or prediction labels path not provided."}
    )

    if features_csv is None or not features_csv.exists():
        ml_summary: dict[str, Any] = {
            "features_loaded": False,
            "reason": f"Feature CSV not found ({features_csv}). Run Stage 5 or image feature extraction first.",
            "pca": {"pca_completed": False},
            "classification": {"classification_completed": False},
        }
    else:
        df = pd.read_csv(features_csv)
        feature_cols = _select_feature_columns(df, target_col)
        if not feature_cols or df.empty:
            ml_summary = {
                "features_loaded": False,
                "reason": "Feature CSV is empty or contains no usable numeric feature columns.",
                "pca": {"pca_completed": False},
                "classification": {"classification_completed": False},
            }
        else:
            imputer = SimpleImputer(strategy="median")
            X = imputer.fit_transform(df[feature_cols])
            y = df[target_col] if target_col in df.columns else None

            pca_res = run_pca_analysis(X, y, output_dir, seed=seed)
            if y is not None:
                valid_mask = y.notna().to_numpy()
                cls_res = run_classifiers(
                    X[valid_mask], y.loc[valid_mask], feature_cols, output_dir, seed=seed
                )
            else:
                cls_res = {
                    "classification_completed": False,
                    "reason": f"Target column `{target_col}` not present in {features_csv}; supervised Random Forest/SVM requires class labels.",
                }

            ml_summary = {
                "features_loaded": True,
                "rows": int(len(df)),
                "feature_columns": feature_cols,
                "pca": pca_res,
                "classification": cls_res,
            }

    report = {
        "pose_evaluation": pose_summary,
        "ml_analysis": ml_summary,
    }
    (output_dir / "stage6_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 6: Pose metrics, PCA, Random Forest & SVM evaluation.")
    parser.add_argument("--features-csv", type=Path, default=Path("outputs/tracking/tracked_features.csv"))
    parser.add_argument("--gt-labels-dir", type=Path, default=Path("outputs/yolo_pose_dataset/labels/val"))
    parser.add_argument("--pred-labels-dir", type=Path, default=Path("outputs/pose_training/yolo_pose/val_pred_labels"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--target-col", type=str, default="label")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_stage6(
        features_csv=args.features_csv,
        gt_labels_dir=args.gt_labels_dir,
        pred_labels_dir=args.pred_labels_dir,
        output_dir=args.output_dir,
        target_col=args.target_col,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
