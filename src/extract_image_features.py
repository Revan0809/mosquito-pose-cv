"""Extract uniform OpenCV color, texture, edge, and contour features from mosquito images.

Used when datasets contain species-labeled images without 4-keypoint pose labels.
Every image is processed uniformly (without using class-dependent annotations) so
downstream Random Forest / SVM / PCA analysis has zero label or crop leakage.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def extract_single_image_features(image_bgr: np.ndarray, size: int = 256) -> dict[str, float]:
    """Compute color, HSV histogram, edge/texture, and contour shape features."""
    resized = cv2.resize(image_bgr, (size, size), interpolation=cv2.INTER_AREA)

    # Apply LAB CLAHE consistently
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab_clahe = cv2.merge((clahe.apply(l_ch), a_ch, b_ch))
    bgr_norm = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)

    hsv = cv2.cvtColor(bgr_norm, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr_norm, cv2.COLOR_BGR2GRAY)

    feats: dict[str, float] = {}

    # Color channel statistics (BGR & HSV & LAB)
    for prefix, arr, names in (
        ("bgr", bgr_norm, ("b", "g", "r")),
        ("hsv", hsv, ("h", "s", "v")),
        ("lab", lab_clahe, ("l", "a", "b")),
    ):
        for ch_idx, ch_name in enumerate(names):
            vals = arr[:, :, ch_idx].astype(np.float32)
            feats[f"{prefix}_{ch_name}_mean"] = float(np.mean(vals))
            feats[f"{prefix}_{ch_name}_std"] = float(np.std(vals))

    # Normalized Hue histogram (8 bins) & Saturation histogram (4 bins)
    h_hist = cv2.calcHist([hsv], [0], None, [8], [0, 180]).flatten()
    h_hist = h_hist / max(1.0, float(h_hist.sum()))
    for idx, val in enumerate(h_hist):
        feats[f"hue_bin_{idx}"] = float(val)

    s_hist = cv2.calcHist([hsv], [1], None, [4], [0, 256]).flatten()
    s_hist = s_hist / max(1.0, float(s_hist.sum()))
    for idx, val in enumerate(s_hist):
        feats[f"sat_bin_{idx}"] = float(val)

    # Edge & texture statistics
    edges = cv2.Canny(gray, 50, 150)
    feats["canny_edge_density"] = float(np.mean(edges > 0))

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    feats["sobel_mag_mean"] = float(np.mean(grad_mag))
    feats["sobel_mag_std"] = float(np.std(grad_mag))
    feats["laplacian_var"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Foreground contour morphology (inverted Otsu on blurred gray)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        perim = float(cv2.arcLength(largest, True))
        _, _, bw, bh = cv2.boundingRect(largest)
        hull_area = float(cv2.contourArea(cv2.convexHull(largest)))
        hu = cv2.HuMoments(cv2.moments(largest)).flatten()
        hu_log = [float(-np.sign(h) * np.log10(abs(h) + 1e-12)) for h in hu[:3]]

        feats["fg_area_ratio"] = area / float(size * size)
        feats["fg_aspect_ratio"] = float(bw) / max(1.0, float(bh))
        feats["fg_solidity"] = area / max(1.0, hull_area)
        feats["fg_circularity"] = (4.0 * math.pi * area) / max(1.0, perim * perim)
        feats["hu_0"] = hu_log[0]
        feats["hu_1"] = hu_log[1]
        feats["hu_2"] = hu_log[2]
    else:
        for key in (
            "fg_area_ratio",
            "fg_aspect_ratio",
            "fg_solidity",
            "fg_circularity",
            "hu_0",
            "hu_1",
            "hu_2",
        ):
            feats[key] = 0.0

    return feats


def extract_dataset_features(data_dir: Path, output_csv: Path) -> pd.DataFrame:
    """Extract features from all images organized as `data_dir/<species>/<img_file>`."""
    rows: list[dict[str, Any]] = []
    for img_path in sorted(data_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        rel = img_path.relative_to(data_dir)
        species = rel.parts[0] if len(rel.parts) >= 2 else "unknown"

        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            continue

        feats = extract_single_image_features(img)
        row: dict[str, Any] = {
            "source": str(rel).replace("\\", "/"),
            "frame_idx": 0,
            "label": species,
        }
        row.update(feats)
        rows.append(row)

    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract uniform OpenCV image features for ML/PCA.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/features/mosquito_image_features.csv"))
    args = parser.parse_args()

    df = extract_dataset_features(args.data_dir, args.output_csv)
    print(f"Extracted {len(df)} rows x {len(df.columns)} columns -> {args.output_csv}")


if __name__ == "__main__":
    main()
