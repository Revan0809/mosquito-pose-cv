"""Stage 5b: Lucas-Kanade optical flow + CSRT keypoint tracking & feature extraction.

If videos exist in `--data-dir`:
1. Initializes the mosquito bounding box and 4 keypoints on frame 0 (via `--init-json`
   or an optional trained YOLO Pose `--weights` model).
2. Tracks the mosquito ROI across frames using OpenCV CSRT (`cv2.TrackerCSRT_create`)
   and optionally tracks local patches around each keypoint with CSRT.
3. Tracks the 4 keypoints (`Head Center`, `Thorax Center`, `Abdomen Base`, `Abdomen Tip`)
   using Lucas-Kanade sparse optical flow (`cv2.calcOpticalFlowPyrLK`) with
   forward-backward consistency checking.
4. Computes geometric features per frame and saves them to CSV (`outputs/tracking/`).

If no videos exist in `--data-dir`, clearly reports that video tracking was skipped
without inventing synthetic data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Ensure project root is importable when invoked as `python src/track_and_extract.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.features import KEYPOINTS, extract_features_from_records

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}
SKELETON_EDGES = [
    ("Head Center", "Thorax Center"),
    ("Thorax Center", "Abdomen Base"),
    ("Abdomen Base", "Abdomen Tip"),
]


def create_csrt_tracker() -> Any:
    """Create an OpenCV CSRT tracker compatible across OpenCV 4.x builds."""
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
        return cv2.legacy.TrackerCSRT_create()
    raise RuntimeError("CSRT tracker is unavailable; install `opencv-contrib-python`.")


def _bbox_from_keypoints(
    kps: dict[str, tuple[float, float] | None],
    frame_w: int,
    frame_h: int,
    pad: int = 24,
) -> tuple[int, int, int, int]:
    pts = [p for p in kps.values() if p is not None]
    if not pts:
        return (0, 0, frame_w, frame_h)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1 = max(0, int(min(xs)) - pad)
    y1 = max(0, int(min(ys)) - pad)
    x2 = min(frame_w, int(max(xs)) + pad)
    y2 = min(frame_h, int(max(ys)) + pad)
    return (x1, y1, max(8, x2 - x1), max(8, y2 - y1))


def _infer_frame0_with_yolo(
    frame: np.ndarray, weights_path: Path
) -> tuple[tuple[int, int, int, int], dict[str, tuple[float, float] | None]]:
    """Run YOLO Pose on frame 0 to get initial bbox and 4 keypoints."""
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    results = model.predict(source=frame, verbose=False)
    if not results or results[0].keypoints is None or len(results[0].boxes) == 0:
        raise RuntimeError("YOLO Pose detected no mosquito in frame 0.")

    box_xyxy = results[0].boxes.xyxy[0].cpu().numpy()
    bbox = (
        int(box_xyxy[0]),
        int(box_xyxy[1]),
        max(8, int(box_xyxy[2] - box_xyxy[0])),
        max(8, int(box_xyxy[3] - box_xyxy[1])),
    )
    xy = results[0].keypoints.xy[0].cpu().numpy()
    kps: dict[str, tuple[float, float] | None] = {}
    for idx, name in enumerate(KEYPOINTS):
        if idx < len(xy) and (xy[idx][0] > 0 or xy[idx][1] > 0):
            kps[name] = (float(xy[idx][0]), float(xy[idx][1]))
        else:
            kps[name] = None
    return bbox, kps


def track_video_keypoints(
    video_path: Path,
    init_keypoints: dict[str, tuple[float, float] | None],
    init_bbox: tuple[int, int, int, int] | None = None,
    output_csv: Path | None = None,
    output_video: Path | None = None,
    fb_threshold_px: float = 2.5,
    patch_radius: int = 12,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Track keypoints in a single video with Lucas-Kanade optical flow + CSRT.

    Tracks:
    - Mosquito ROI bounding box via CSRT
    - Per-keypoint local patches via CSRT (used as drift check / fallback)
    - Per-keypoint coordinates via pyramidal Lucas-Kanade optical flow with
      forward-backward error check
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    ok, frame0 = cap.read()
    if not ok or frame0 is None:
        cap.release()
        raise RuntimeError(f"Could not read frame 0 from video: {video_path}")

    h, w = frame0.shape[:2]
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    if init_bbox is None:
        init_bbox = _bbox_from_keypoints(init_keypoints, w, h)

    # Initialize CSRT for full mosquito bbox + optional per-keypoint patch trackers
    bbox_tracker = create_csrt_tracker()
    bbox_tracker.init(frame0, init_bbox)

    kp_csrt_trackers: dict[str, Any] = {}
    for kp_name, pt in init_keypoints.items():
        if pt is None:
            continue
        px = max(0, min(w - 2 * patch_radius, int(pt[0]) - patch_radius))
        py = max(0, min(h - 2 * patch_radius, int(pt[1]) - patch_radius))
        pw = min(2 * patch_radius, w - px)
        ph = min(2 * patch_radius, h - py)
        if pw >= 6 and ph >= 6:
            tr = create_csrt_tracker()
            tr.init(frame0, (px, py, pw, ph))
            kp_csrt_trackers[kp_name] = tr

    lk_params = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    prev_gray = cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
    current_kps = dict(init_keypoints)

    writer = None
    if output_video is not None:
        output_video.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_video), fourcc, fps, (w, h))

    records: list[dict[str, Any]] = []
    lk_success_frames = 0
    csrt_success_frames = 0

    def _record_and_draw(
        frame_bgr: np.ndarray,
        frame_idx: int,
        kps_map: dict[str, tuple[float, float] | None],
        bbox_rect: tuple[int, int, int, int],
        csrt_ok: bool,
        lk_ok_count: int,
    ) -> None:
        records.append(
            {
                "source": video_path.name,
                "frame_idx": frame_idx,
                "keypoints": dict(kps_map),
                "extra": {
                    "csrt_bbox_x": bbox_rect[0],
                    "csrt_bbox_y": bbox_rect[1],
                    "csrt_bbox_w": bbox_rect[2],
                    "csrt_bbox_h": bbox_rect[3],
                    "csrt_ok": int(csrt_ok),
                    "lk_valid_kpts": lk_ok_count,
                },
            }
        )
        if writer is not None:
            vis = frame_bgr.copy()
            bx, by, bw, bh = [int(v) for v in bbox_rect]
            cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 180, 0), 2)
            for a_name, b_name in SKELETON_EDGES:
                pa, pb = kps_map.get(a_name), kps_map.get(b_name)
                if pa is not None and pb is not None:
                    cv2.line(vis, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (0, 255, 255), 2)
            for kp_name, pt in kps_map.items():
                if pt is not None:
                    cv2.circle(vis, (int(pt[0]), int(pt[1])), 4, (0, 0, 255), -1)
            writer.write(vis)

    _record_and_draw(frame0, 0, current_kps, init_bbox, True, sum(v is not None for v in current_kps.values()))
    csrt_success_frames += 1
    lk_success_frames += 1

    frame_idx = 1
    while True:
        if max_frames is not None and frame_idx >= max_frames:
            break
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        csrt_ok, new_bbox = bbox_tracker.update(frame)
        if csrt_ok:
            csrt_success_frames += 1
            bbox_tuple = tuple(int(round(v)) for v in new_bbox)
        else:
            bbox_tuple = init_bbox

        # Update CSRT keypoint patch trackers as secondary reference
        csrt_kp_pts: dict[str, tuple[float, float]] = {}
        for kp_name, tr in kp_csrt_trackers.items():
            ok_pt, box_pt = tr.update(frame)
            if ok_pt:
                csrt_kp_pts[kp_name] = (box_pt[0] + box_pt[2] / 2.0, box_pt[1] + box_pt[3] / 2.0)

        # Update keypoints with forward-backward Lucas-Kanade optical flow
        active_names = [n for n in KEYPOINTS if current_kps.get(n) is not None]
        next_kps: dict[str, tuple[float, float] | None] = {n: None for n in KEYPOINTS}
        lk_valid = 0

        if active_names:
            p0 = np.array([[current_kps[n]] for n in active_names], dtype=np.float32)
            p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **lk_params)
            p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, **lk_params)

            for idx, kp_name in enumerate(active_names):
                fwd_ok = bool(st_fwd[idx][0] == 1)
                bwd_ok = bool(st_bwd[idx][0] == 1)
                fb_err = float(np.linalg.norm(p0[idx][0] - p0_back[idx][0]))
                nx, ny = float(p1[idx][0][0]), float(p1[idx][0][1])

                if fwd_ok and bwd_ok and fb_err <= fb_threshold_px and 0 <= nx < w and 0 <= ny < h:
                    next_kps[kp_name] = (nx, ny)
                    lk_valid += 1
                elif kp_name in csrt_kp_pts:
                    # Fallback to CSRT patch center if optical flow fails FB check
                    next_kps[kp_name] = csrt_kp_pts[kp_name]

        if lk_valid > 0:
            lk_success_frames += 1

        current_kps = next_kps
        prev_gray = gray
        _record_and_draw(frame, frame_idx, current_kps, bbox_tuple, csrt_ok, lk_valid)
        frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()

    df = extract_features_from_records(records, output_csv=output_csv)
    return {
        "video": str(video_path),
        "frames_processed": len(records),
        "csrt_bbox_tracked_frames": csrt_success_frames,
        "lk_tracked_frames": lk_success_frames,
        "features_csv": str(output_csv) if output_csv and not df.empty else None,
        "tracked_video": str(output_video) if output_video else None,
    }


def load_init_keypoints_map(init_json: Path | None) -> dict[str, dict[str, Any]]:
    """Load per-video initial keypoint definitions from JSON if provided."""
    if init_json is None or not init_json.exists():
        return {}
    return json.loads(init_json.read_text(encoding="utf-8"))


def run_video_pipeline(
    data_dir: Path,
    output_dir: Path,
    init_json: Path | None = None,
    weights: Path | None = None,
    save_video: bool = False,
) -> dict[str, Any]:
    """Discover videos in `data_dir`, run LK + CSRT tracking, and save CSV features."""
    output_dir.mkdir(parents=True, exist_ok=True)
    videos = (
        sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
        if data_dir.exists()
        else []
    )

    if not videos:
        report = {
            "videos_found": 0,
            "tracked_videos": 0,
            "skipped_reason": "No video files found in data/. Stage 5 video tracking applies only when videos are present.",
            "results": [],
        }
        (output_dir / "stage5_tracking_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    init_map = load_init_keypoints_map(init_json)
    results: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for vid in videos:
        init_entry = init_map.get(vid.name)
        init_kps: dict[str, tuple[float, float] | None] | None = None
        init_bbox: tuple[int, int, int, int] | None = None

        if init_entry and "keypoints" in init_entry:
            init_kps = {
                kp: (tuple(init_entry["keypoints"][kp]) if init_entry["keypoints"].get(kp) else None)
                for kp in KEYPOINTS
            }
            if "bbox" in init_entry:
                init_bbox = tuple(int(v) for v in init_entry["bbox"])
        elif weights is not None and weights.exists():
            cap = cv2.VideoCapture(str(vid))
            ok, frame0 = cap.read()
            cap.release()
            if ok and frame0 is not None:
                init_bbox, init_kps = _infer_frame0_with_yolo(frame0, weights)

        if init_kps is None:
            skipped.append(
                {
                    "video": str(vid),
                    "reason": "No initial keypoints provided (`--init-json`) and no trained YOLO Pose `--weights` available.",
                }
            )
            continue

        out_csv = output_dir / f"{vid.stem}_features.csv"
        out_vid = (output_dir / f"{vid.stem}_tracked.mp4") if save_video else None
        res = track_video_keypoints(
            video_path=vid,
            init_keypoints=init_kps,
            init_bbox=init_bbox,
            output_csv=out_csv,
            output_video=out_vid,
        )
        results.append(res)

    report = {
        "videos_found": len(videos),
        "tracked_videos": len(results),
        "skipped_videos": skipped,
        "results": results,
    }
    (output_dir / "stage5_tracking_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 5: LK + CSRT video tracking and geometric features.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/tracking"))
    parser.add_argument("--init-json", type=Path, default=None, help="JSON mapping video name -> frame-0 keypoints.")
    parser.add_argument("--weights", type=Path, default=None, help="Optional trained YOLO Pose best.pt weights.")
    parser.add_argument("--save-video", action="store_true", help="Save annotated tracking visualization video.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_video_pipeline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        init_json=args.init_json,
        weights=args.weights,
        save_video=args.save_video,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
