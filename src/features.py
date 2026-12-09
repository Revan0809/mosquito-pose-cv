"""Stage 5a: Geometric feature extraction from mosquito keypoints.

Computes pairwise keypoint distances, body length, joint angles,
body orientation, and optional inter-frame speed, and exports to CSV.
Works on both tracked video frames and static annotated YOLO Pose images.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

KEYPOINTS = ["Head Center", "Thorax Center", "Abdomen Base", "Abdomen Tip"]


def euclidean_distance(p1: tuple[float, float] | None, p2: tuple[float, float] | None) -> float:
    """Return Euclidean distance between two 2D points, or NaN if either is missing."""
    if p1 is None or p2 is None:
        return float("nan")
    return float(math.hypot(p2[0] - p1[0], p2[1] - p1[1]))


def angle_three_points_deg(
    a: tuple[float, float] | None,
    b: tuple[float, float] | None,
    c: tuple[float, float] | None,
) -> float:
    """Return interior angle ABC (at vertex `b`) in degrees [0, 180], or NaN if invalid."""
    if a is None or b is None or c is None:
        return float("nan")
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    norm1 = math.hypot(*v1)
    norm2 = math.hypot(*v2)
    if norm1 == 0.0 or norm2 == 0.0:
        return float("nan")
    cos_theta = (v1[0] * v2[0] + v1[1] * v2[1]) / (norm1 * norm2)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return float(math.degrees(math.acos(cos_theta)))


def orientation_deg(
    tail: tuple[float, float] | None,
    head: tuple[float, float] | None,
) -> float:
    """Return heading angle in degrees [-180, 180] from `tail` toward `head`.

    Uses standard math orientation (y inverted from image coordinates so +90 deg is up).
    """
    if tail is None or head is None:
        return float("nan")
    dx = head[0] - tail[0]
    dy = -(head[1] - tail[1])
    if dx == 0.0 and dy == 0.0:
        return float("nan")
    return float(math.degrees(math.atan2(dy, dx)))


def compute_pose_features(
    keypoints: dict[str, tuple[float, float] | None],
    prev_thorax: tuple[float, float] | None = None,
) -> dict[str, float]:
    """Compute geometric features from the 4 canonical mosquito keypoints."""
    head = keypoints.get("Head Center")
    thorax = keypoints.get("Thorax Center")
    abd_base = keypoints.get("Abdomen Base")
    abd_tip = keypoints.get("Abdomen Tip")

    d_head_thorax = euclidean_distance(head, thorax)
    d_thorax_abd_base = euclidean_distance(thorax, abd_base)
    d_abd_base_tip = euclidean_distance(abd_base, abd_tip)
    d_head_abd_tip = euclidean_distance(head, abd_tip)

    segments = [d_head_thorax, d_thorax_abd_base, d_abd_base_tip]
    body_length = (
        float(sum(segments))
        if all(not math.isnan(s) for s in segments)
        else float("nan")
    )
    abdomen_ratio = (
        float(d_abd_base_tip / body_length)
        if (not math.isnan(body_length) and body_length > 0.0 and not math.isnan(d_abd_base_tip))
        else float("nan")
    )
    straightness = (
        float(d_head_abd_tip / body_length)
        if (not math.isnan(body_length) and body_length > 0.0 and not math.isnan(d_head_abd_tip))
        else float("nan")
    )

    ang_head_thorax_abdbase = angle_three_points_deg(head, thorax, abd_base)
    ang_thorax_abdbase_abdtip = angle_three_points_deg(thorax, abd_base, abd_tip)

    tail_anchor = abd_tip if abd_tip is not None else abd_base
    head_anchor = head if head is not None else thorax
    heading = orientation_deg(tail_anchor, head_anchor)

    thorax_speed = euclidean_distance(prev_thorax, thorax) if prev_thorax is not None else 0.0

    return {
        "dist_head_thorax": round(d_head_thorax, 4) if not math.isnan(d_head_thorax) else np.nan,
        "dist_thorax_abdomen_base": round(d_thorax_abd_base, 4) if not math.isnan(d_thorax_abd_base) else np.nan,
        "dist_abdomen_base_tip": round(d_abd_base_tip, 4) if not math.isnan(d_abd_base_tip) else np.nan,
        "dist_head_abdomen_tip": round(d_head_abd_tip, 4) if not math.isnan(d_head_abd_tip) else np.nan,
        "body_length": round(body_length, 4) if not math.isnan(body_length) else np.nan,
        "abdomen_ratio": round(abdomen_ratio, 4) if not math.isnan(abdomen_ratio) else np.nan,
        "body_straightness": round(straightness, 4) if not math.isnan(straightness) else np.nan,
        "angle_head_thorax_abdomen_base_deg": (
            round(ang_head_thorax_abdbase, 4) if not math.isnan(ang_head_thorax_abdbase) else np.nan
        ),
        "angle_thorax_abdomen_base_tip_deg": (
            round(ang_thorax_abdbase_abdtip, 4) if not math.isnan(ang_thorax_abdbase_abdtip) else np.nan
        ),
        "orientation_deg": round(heading, 4) if not math.isnan(heading) else np.nan,
        "thorax_displacement_px": round(thorax_speed, 4) if not math.isnan(thorax_speed) else np.nan,
    }


def extract_features_from_records(
    records: list[dict[str, Any]],
    output_csv: Path | None = None,
) -> pd.DataFrame:
    """Convert a sequence of frame/image keypoint records into a features DataFrame."""
    rows: list[dict[str, Any]] = []
    prev_thorax: tuple[float, float] | None = None
    prev_source: str | None = None

    for rec in records:
        source_id = str(rec.get("source", ""))
        if source_id != prev_source:
            prev_thorax = None
            prev_source = source_id

        kps: dict[str, tuple[float, float] | None] = rec["keypoints"]
        feats = compute_pose_features(kps, prev_thorax=prev_thorax)
        thorax = kps.get("Thorax Center")
        if thorax is not None:
            prev_thorax = thorax

        row: dict[str, Any] = {
            "source": source_id,
            "frame_idx": rec.get("frame_idx", 0),
        }
        if "label" in rec:
            row["label"] = rec["label"]

        for kp_name in KEYPOINTS:
            slug = kp_name.lower().replace(" ", "_")
            pt = kps.get(kp_name)
            row[f"{slug}_x"] = round(pt[0], 3) if pt is not None else np.nan
            row[f"{slug}_y"] = round(pt[1], 3) if pt is not None else np.nan

        row.update(feats)
        for extra_k, extra_v in rec.get("extra", {}).items():
            row[extra_k] = extra_v
        rows.append(row)

    df = pd.DataFrame(rows)
    if output_csv is not None and not df.empty:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
    return df
