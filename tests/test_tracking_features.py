"""Unit tests for Stage 5 geometric features and LK + CSRT video tracking."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.features import compute_pose_features, extract_features_from_records
from src.track_and_extract import run_video_pipeline, track_video_keypoints


def test_compute_pose_features_exact_geometry() -> None:
    # Vertical straight mosquito facing up: Tip(100,100) -> Base(100,80) -> Thorax(100,50) -> Head(100,30)
    kps = {
        "Head Center": (100.0, 30.0),
        "Thorax Center": (100.0, 50.0),
        "Abdomen Base": (100.0, 80.0),
        "Abdomen Tip": (100.0, 100.0),
    }
    feats = compute_pose_features(kps)
    assert feats["dist_head_thorax"] == pytest.approx(20.0)
    assert feats["dist_thorax_abdomen_base"] == pytest.approx(30.0)
    assert feats["dist_abdomen_base_tip"] == pytest.approx(20.0)
    assert feats["dist_head_abdomen_tip"] == pytest.approx(70.0)
    assert feats["body_length"] == pytest.approx(70.0)
    assert feats["angle_head_thorax_abdomen_base_deg"] == pytest.approx(180.0)
    assert feats["angle_thorax_abdomen_base_tip_deg"] == pytest.approx(180.0)
    assert feats["orientation_deg"] == pytest.approx(90.0)


def test_compute_pose_features_right_angle() -> None:
    kps = {
        "Head Center": (10.0, 0.0),
        "Thorax Center": (0.0, 0.0),
        "Abdomen Base": (0.0, 10.0),
        "Abdomen Tip": (0.0, 20.0),
    }
    feats = compute_pose_features(kps)
    assert feats["angle_head_thorax_abdomen_base_deg"] == pytest.approx(90.0)
    assert feats["angle_thorax_abdomen_base_tip_deg"] == pytest.approx(180.0)


def test_track_synthetic_video_lk_and_csrt(tmp_path: Path) -> None:
    vid_path = tmp_path / "synthetic.avi"
    w, h = 160, 120
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))

    init_kps = {
        "Head Center": (40.0, 60.0),
        "Thorax Center": (60.0, 60.0),
        "Abdomen Base": (80.0, 60.0),
        "Abdomen Tip": (100.0, 60.0),
    }

    for i in range(5):
        frame = np.full((h, w, 3), 220, dtype=np.uint8)
        shift = i * 3
        cv2.ellipse(frame, (70 + shift, 60), (35, 10), 0, 0, 360, (40, 40, 40), -1)
        # Add high-contrast markers so optical flow and CSRT have crisp texture
        for name, (kx, ky) in init_kps.items():
            cv2.circle(frame, (int(kx + shift), int(ky)), 3, (10, 10, 200), -1)
        writer.write(frame)
    writer.release()

    csv_out = tmp_path / "tracked_features.csv"
    res = track_video_keypoints(
        video_path=vid_path,
        init_keypoints=init_kps,
        output_csv=csv_out,
    )
    assert res["frames_processed"] == 5
    assert res["csrt_bbox_tracked_frames"] >= 4
    assert res["lk_tracked_frames"] >= 4
    assert csv_out.exists()

    df = pd.read_csv(csv_out)
    assert len(df) == 5
    assert "body_length" in df.columns
    assert "orientation_deg" in df.columns


def test_run_video_pipeline_empty_dir(tmp_path: Path) -> None:
    empty_data = tmp_path / "data"
    empty_data.mkdir()
    out_dir = tmp_path / "out"
    rep = run_video_pipeline(empty_data, out_dir)
    assert rep["videos_found"] == 0
    assert rep["tracked_videos"] == 0
