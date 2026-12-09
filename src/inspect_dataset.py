"""Stage 1: Dataset inspection and sample grid generation.

Scans `data/` without modifying any original files and reports:
- File types present
- Number of images and videos
- Image dimensions and channel counts
- Label format(s), unlabeled files, and class balance
- Corrupt or unreadable image/video files
- A 3x3 grid of up to 9 sample images saved to `outputs/samples.png`
"""

from __future__ import annotations

import argparse
import json
import random
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}
LABEL_EXTENSIONS = {".txt", ".json", ".xml", ".csv", ".yaml", ".yml", ".h5"}
IGNORED_FILENAMES = {".gitkeep", ".ds_store", "thumbs.db"}
IGNORED_TXT_NAMES = {"classes.txt", "notes.txt", "readme.txt"}


def collect_files(data_dir: Path) -> list[Path]:
    """Return all non-ignored files recursively under `data_dir`."""
    if not data_dir.exists():
        return []
    return sorted(
        p for p in data_dir.rglob("*")
        if p.is_file() and p.name.lower() not in IGNORED_FILENAMES
    )


def inspect_images(image_paths: list[Path]) -> dict[str, Any]:
    """Validate image readability with OpenCV and collect size statistics."""
    readable: list[dict[str, Any]] = []
    corrupt: list[str] = []
    size_counts: Counter[tuple[int, int]] = Counter()
    channel_counts: Counter[int] = Counter()

    for path in image_paths:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            corrupt.append(str(path))
            continue

        height, width = img.shape[:2]
        channels = 1 if img.ndim == 2 else int(img.shape[2])
        size_counts[(width, height)] += 1
        channel_counts[channels] += 1
        readable.append(
            {
                "path": path,
                "width": width,
                "height": height,
                "channels": channels,
            }
        )

    return {
        "readable": readable,
        "corrupt": corrupt,
        "size_counts": {f"{w}x{h}": count for (w, h), count in size_counts.most_common()},
        "channel_counts": dict(channel_counts),
    }


def inspect_videos(video_paths: list[Path]) -> dict[str, Any]:
    """Validate video readability with OpenCV and collect metadata."""
    readable: list[dict[str, Any]] = []
    corrupt: list[str] = []

    for path in video_paths:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            corrupt.append(str(path))
            cap.release()
            continue

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, _ = cap.read()
        cap.release()

        if not ok or width <= 0 or height <= 0:
            corrupt.append(str(path))
            continue

        readable.append(
            {
                "path": str(path),
                "width": width,
                "height": height,
                "fps": round(fps, 2),
                "frame_count": frame_count,
            }
        )

    return {"readable": readable, "corrupt": corrupt}


def _parse_yolo_txt(label_path: Path) -> tuple[str | None, list[str]]:
    """Inspect a YOLO .txt label file and return detected format and class IDs."""
    text = label_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return "YOLO (empty)", []

    classes: list[str] = []
    formats: set[str] = set()
    for line in text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        classes.append(parts[0])
        if len(parts) == 5:
            formats.add("YOLO bbox (5 cols)")
        elif len(parts) > 5:
            formats.add(f"YOLO pose/poly ({len(parts)} cols)")
        else:
            formats.add(f"txt ({len(parts)} cols)")
    fmt = ", ".join(sorted(formats)) if formats else "txt"
    return fmt, classes


def _parse_coco_or_json(json_path: Path) -> tuple[str, list[str], set[str]]:
    """Inspect a JSON annotation file (COCO, LabelMe, or generic)."""
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return "Invalid JSON", [], set()

    if isinstance(payload, dict) and {"images", "annotations"}.issubset(payload.keys()):
        categories = {
            cat["id"]: cat.get("name", str(cat["id"]))
            for cat in payload.get("categories", [])
            if isinstance(cat, dict) and "id" in cat
        }
        classes = [
            categories.get(ann.get("category_id"), str(ann.get("category_id")))
            for ann in payload.get("annotations", [])
            if isinstance(ann, dict)
        ]
        image_names = {
            Path(img["file_name"]).name
            for img in payload.get("images", [])
            if isinstance(img, dict) and "file_name" in img
        }
        return "COCO JSON", classes, image_names

    if isinstance(payload, dict) and "shapes" in payload:
        classes = [
            str(shape.get("label", "unknown"))
            for shape in payload.get("shapes", [])
            if isinstance(shape, dict)
        ]
        img_name = Path(payload["imagePath"]).name if payload.get("imagePath") else json_path.stem
        return "LabelMe JSON", classes, {img_name}

    return "Generic JSON", [], set()


def _parse_voc_xml(xml_path: Path) -> tuple[str, list[str]]:
    """Inspect a Pascal VOC XML annotation file."""
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return "Invalid XML", []
    classes = [elem.text.strip() for elem in root.findall(".//object/name") if elem.text]
    return "Pascal VOC XML", classes


def inspect_labels(
    data_dir: Path,
    image_paths: list[Path],
    label_paths: list[Path],
) -> dict[str, Any]:
    """Detect annotation format(s), unlabeled images, and class balance."""
    detected_formats: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    labeled_stems: set[str] = set()
    coco_labeled_names: set[str] = set()

    for lp in label_paths:
        ext = lp.suffix.lower()
        if ext == ".txt":
            if lp.name.lower() in IGNORED_TXT_NAMES:
                continue
            fmt, classes = _parse_yolo_txt(lp)
            if fmt:
                detected_formats[fmt] += 1
            class_counts.update(classes)
            labeled_stems.add(lp.stem)
        elif ext == ".json":
            fmt, classes, img_names = _parse_coco_or_json(lp)
            detected_formats[fmt] += 1
            class_counts.update(classes)
            coco_labeled_names.update(img_names)
            if fmt == "LabelMe JSON":
                labeled_stems.add(lp.stem)
        elif ext == ".xml":
            fmt, classes = _parse_voc_xml(lp)
            detected_formats[fmt] += 1
            class_counts.update(classes)
            labeled_stems.add(lp.stem)
        elif ext in {".csv", ".h5"}:
            detected_formats[f"Tabular/DLC ({ext})"] += 1
        elif ext in {".yaml", ".yml"}:
            detected_formats[f"YAML config ({ext})"] += 1

    # Check folder-based class organization if no explicit annotation classes exist
    folder_classes: Counter[str] = Counter()
    for img_path in image_paths:
        rel_parts = img_path.relative_to(data_dir).parts
        if len(rel_parts) >= 2:
            folder_classes[rel_parts[-2]] += 1

    unlabeled_images: list[str] = []
    if label_paths:
        for img_path in image_paths:
            if (
                img_path.stem not in labeled_stems
                and img_path.name not in coco_labeled_names
            ):
                unlabeled_images.append(str(img_path))
    else:
        unlabeled_images = [str(p) for p in image_paths]

    return {
        "detected_formats": dict(detected_formats),
        "annotation_class_balance": dict(class_counts.most_common()),
        "folder_class_balance": dict(folder_classes.most_common()),
        "unlabeled_image_count": len(unlabeled_images),
        "unlabeled_images_sample": unlabeled_images[:20],
    }


def save_sample_grid(
    readable_images: list[dict[str, Any]],
    output_path: Path,
    num_samples: int = 9,
    seed: int = 42,
) -> bool:
    """Save up to `num_samples` readable images in a 3x3 grid."""
    if not readable_images:
        return False

    rng = random.Random(seed)
    count = min(num_samples, len(readable_images))
    selected = (
        readable_images
        if len(readable_images) <= num_samples
        else rng.sample(readable_images, count)
    )

    rows, cols = 3, 3
    fig, axes = plt.subplots(rows, cols, figsize=(12, 12))
    axes_flat = axes.flatten()

    for idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if idx >= len(selected):
            continue

        item = selected[idx]
        img = cv2.imread(str(item["path"]), cv2.IMREAD_COLOR)
        if img is None:
            ax.set_title(f"{item['path'].name}\n(read error)", fontsize=9)
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)
        ax.set_title(
            f"{item['path'].name}\n{item['width']}x{item['height']} (ch={item['channels']})",
            fontsize=9,
        )

    fig.suptitle(f"Dataset Sample Grid ({count} image(s))", fontsize=14)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return True


def run_inspection(data_dir: Path, outputs_dir: Path, seed: int = 42) -> dict[str, Any]:
    """Run full dataset inspection and save report + sample grid."""
    all_files = collect_files(data_dir)
    ext_counts = Counter(p.suffix.lower() or "<no_ext>" for p in all_files)

    image_paths = [p for p in all_files if p.suffix.lower() in IMAGE_EXTENSIONS]
    video_paths = [p for p in all_files if p.suffix.lower() in VIDEO_EXTENSIONS]
    label_paths = [p for p in all_files if p.suffix.lower() in LABEL_EXTENSIONS]
    other_paths = [
        str(p)
        for p in all_files
        if p.suffix.lower() not in (IMAGE_EXTENSIONS | VIDEO_EXTENSIONS | LABEL_EXTENSIONS)
    ]

    image_stats = inspect_images(image_paths)
    video_stats = inspect_videos(video_paths)
    label_stats = inspect_labels(data_dir, image_paths, label_paths)

    samples_path = outputs_dir / "samples.png"
    samples_created = save_sample_grid(
        image_stats["readable"], samples_path, num_samples=9, seed=seed
    )

    report = {
        "data_dir": str(data_dir),
        "total_files": len(all_files),
        "file_types": dict(ext_counts.most_common()),
        "images": {
            "total": len(image_paths),
            "readable": len(image_stats["readable"]),
            "corrupt_count": len(image_stats["corrupt"]),
            "corrupt_files": image_stats["corrupt"][:20],
            "sizes": image_stats["size_counts"],
            "channels": image_stats["channel_counts"],
        },
        "videos": {
            "total": len(video_paths),
            "readable": len(video_stats["readable"]),
            "corrupt_count": len(video_stats["corrupt"]),
            "corrupt_files": video_stats["corrupt"][:20],
            "metadata": video_stats["readable"],
        },
        "labels": label_stats,
        "other_files_count": len(other_paths),
        "other_files_sample": other_paths[:20],
        "samples_grid_saved": samples_created,
        "samples_grid_path": str(samples_path) if samples_created else None,
    }

    outputs_dir.mkdir(parents=True, exist_ok=True)
    report_path = outputs_dir / "stage1_inspection_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect mosquito dataset in data/.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = run_inspection(args.data_dir, args.outputs_dir, seed=args.seed)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
