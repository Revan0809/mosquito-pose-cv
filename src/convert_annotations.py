"""Stage 3: Convert manual annotations to YOLO Pose and DeepLabCut formats and validate.

Supports exporting from:
- COCO Keypoints JSON (`.json`, e.g., CVAT "COCO Keypoints 1.0")
- CVAT for images XML (`.xml`, e.g., CVAT "CVAT for images 1.1")
- DeepLabCut CollectedData CSV (`.csv`)

Outputs:
- `<output_dir>/yolo/labels/<stem>.txt` (YOLO Pose format)
- `<output_dir>/yolo/classes.txt` and `keypoints_meta.json`
- `<output_dir>/deeplabcut/CollectedData_<scorer>.csv`
- `<output_dir>/validation_report.json` (checks missing keypoints & out-of-bounds points)
"""

from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2

KEYPOINTS = ["Head Center", "Thorax Center", "Abdomen Base", "Abdomen Tip"]
SKELETON_EDGES = [[0, 1], [1, 2], [2, 3]]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _norm_name(name: str) -> str:
    """Normalize keypoint names for resilient matching across tools."""
    return "".join(ch for ch in name.lower() if ch.isalnum())


NORMALIZED_KP_MAP = {_norm_name(kp): kp for kp in KEYPOINTS}


@dataclass
class KeypointSample:
    x: float
    y: float
    v: int  # 0 = missing/not labeled, 1 = occluded, 2 = visible


@dataclass
class InstanceAnnotation:
    class_id: int
    class_name: str
    bbox_xywh: tuple[float, float, float, float] | None  # x_min, y_min, width, height
    keypoints: dict[str, KeypointSample] = field(default_factory=dict)
    bbox_inferred: bool = False


@dataclass
class ImageAnnotation:
    file_name: str
    width: int | None
    height: int | None
    instances: list[InstanceAnnotation] = field(default_factory=list)


def _clamp_bbox(
    x: float, y: float, w: float, h: float, img_w: int, img_h: int
) -> tuple[float, float, float, float]:
    x1 = max(0.0, min(float(img_w), x))
    y1 = max(0.0, min(float(img_h), y))
    x2 = max(x1, min(float(img_w), x + w))
    y2 = max(y1, min(float(img_h), y + h))
    return (x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1))


def _infer_bbox_from_keypoints(
    kps: dict[str, KeypointSample], img_w: int, img_h: int, pad_ratio: float = 0.15
) -> tuple[float, float, float, float]:
    """Compute a fallback bounding box around labeled keypoints when no bbox was exported."""
    pts = [(kp.x, kp.y) for kp in kps.values() if kp.v > 0]
    if not pts:
        return (0.0, 0.0, float(img_w), float(img_h))

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_w = max(max_x - min_x, 20.0)
    span_h = max(max_y - min_y, 20.0)
    pad = max(span_w, span_h) * pad_ratio
    return _clamp_bbox(
        min_x - pad,
        min_y - pad,
        (max_x - min_x) + 2 * pad,
        (max_y - min_y) + 2 * pad,
        img_w,
        img_h,
    )


def _resolve_image_size(file_name: str, images_dir: Path | None) -> tuple[int | None, int | None]:
    """Read (width, height) from disk if missing in the annotation export."""
    if images_dir is None or not images_dir.exists():
        return None, None

    candidate = images_dir / file_name
    if not candidate.exists():
        matches = list(images_dir.rglob(Path(file_name).name))
        if not matches:
            return None, None
        candidate = matches[0]

    img = cv2.imread(str(candidate), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None, None
    h, w = img.shape[:2]
    return int(w), int(h)


def parse_coco_keypoints(json_path: Path) -> tuple[list[ImageAnnotation], dict[int, str]]:
    """Parse COCO Keypoints JSON into internal ImageAnnotation structures."""
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    images_by_id = {img["id"]: img for img in payload.get("images", [])}

    categories: dict[int, dict[str, Any]] = {}
    class_id_map: dict[int, int] = {}
    class_names: dict[int, str] = {}
    for idx, cat in enumerate(payload.get("categories", [])):
        cat_id = int(cat["id"])
        categories[cat_id] = cat
        class_id_map[cat_id] = idx
        class_names[idx] = str(cat.get("name", f"class_{idx}"))

    if not class_names:
        class_names[0] = "mosquito"

    grouped: dict[int, ImageAnnotation] = {}
    for img_id, img_meta in images_by_id.items():
        grouped[img_id] = ImageAnnotation(
            file_name=Path(img_meta["file_name"]).name,
            width=int(img_meta["width"]) if "width" in img_meta else None,
            height=int(img_meta["height"]) if "height" in img_meta else None,
        )

    for ann in payload.get("annotations", []):
        img_id = ann.get("image_id")
        if img_id not in grouped:
            continue

        cat_id = int(ann.get("category_id", 1))
        yolo_cls = class_id_map.get(cat_id, 0)
        cls_name = class_names.get(yolo_cls, "mosquito")
        cat_kps = categories.get(cat_id, {}).get("keypoints", KEYPOINTS)

        raw_kps = ann.get("keypoints", [])
        kp_dict: dict[str, KeypointSample] = {}
        for idx in range(0, len(raw_kps) - 2, 3):
            kp_idx = idx // 3
            raw_name = cat_kps[kp_idx] if kp_idx < len(cat_kps) else (
                KEYPOINTS[kp_idx] if kp_idx < len(KEYPOINTS) else f"kp_{kp_idx}"
            )
            canonical = NORMALIZED_KP_MAP.get(_norm_name(raw_name), raw_name)
            x, y, v = float(raw_kps[idx]), float(raw_kps[idx + 1]), int(raw_kps[idx + 2])
            kp_dict[canonical] = KeypointSample(x=x, y=y, v=v)

        bbox = ann.get("bbox")
        bbox_tuple = (
            (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
            if isinstance(bbox, list) and len(bbox) == 4
            else None
        )
        grouped[img_id].instances.append(
            InstanceAnnotation(
                class_id=yolo_cls,
                class_name=cls_name,
                bbox_xywh=bbox_tuple,
                keypoints=kp_dict,
            )
        )

    return list(grouped.values()), class_names


def parse_cvat_xml(xml_path: Path) -> tuple[list[ImageAnnotation], dict[int, str]]:
    """Parse CVAT for images 1.1 XML with `<skeleton>` or `<points>` + `<box>`."""
    root = ET.parse(xml_path).getroot()
    annotations: list[ImageAnnotation] = []
    class_names: dict[int, str] = {0: "mosquito"}

    for img_el in root.findall(".//image"):
        name = Path(img_el.attrib.get("name", "")).name
        width = int(float(img_el.attrib["width"])) if "width" in img_el.attrib else None
        height = int(float(img_el.attrib["height"])) if "height" in img_el.attrib else None

        boxes: list[tuple[float, float, float, float]] = []
        for box_el in img_el.findall("box"):
            xtl = float(box_el.attrib["xtl"])
            ytl = float(box_el.attrib["ytl"])
            xbr = float(box_el.attrib["xbr"])
            ybr = float(box_el.attrib["ybr"])
            boxes.append((xtl, ytl, xbr - xtl, ybr - ytl))

        instances: list[InstanceAnnotation] = []
        skeleton_els = img_el.findall("skeleton")
        for idx, skel_el in enumerate(skeleton_els):
            kp_dict: dict[str, KeypointSample] = {}
            for pt_el in skel_el.findall("points"):
                raw_label = pt_el.attrib.get("label", "")
                canonical = NORMALIZED_KP_MAP.get(_norm_name(raw_label), raw_label)
                coords_str = pt_el.attrib.get("points", "").split(";")[0].strip()
                if "," not in coords_str:
                    continue
                x_str, y_str = coords_str.split(",")[:2]
                outside = pt_el.attrib.get("outside", "0") == "1"
                occluded = pt_el.attrib.get("occluded", "0") == "1"
                v = 0 if outside else (1 if occluded else 2)
                kp_dict[canonical] = KeypointSample(x=float(x_str), y=float(y_str), v=v)

            bbox = boxes[idx] if idx < len(boxes) else None
            instances.append(
                InstanceAnnotation(
                    class_id=0,
                    class_name=skel_el.attrib.get("label", "mosquito"),
                    bbox_xywh=bbox,
                    keypoints=kp_dict,
                )
            )

        # Fallback: handle standalone <points> if the user didn't use a <skeleton> tag
        if not skeleton_els and img_el.findall("points"):
            kp_dict = {}
            for pt_el in img_el.findall("points"):
                raw_label = pt_el.attrib.get("label", "")
                canonical = NORMALIZED_KP_MAP.get(_norm_name(raw_label), raw_label)
                coords_str = pt_el.attrib.get("points", "").split(";")[0].strip()
                if "," not in coords_str:
                    continue
                x_str, y_str = coords_str.split(",")[:2]
                outside = pt_el.attrib.get("outside", "0") == "1"
                occluded = pt_el.attrib.get("occluded", "0") == "1"
                v = 0 if outside else (1 if occluded else 2)
                kp_dict[canonical] = KeypointSample(x=float(x_str), y=float(y_str), v=v)

            bbox = boxes[0] if boxes else None
            instances.append(
                InstanceAnnotation(
                    class_id=0,
                    class_name="mosquito",
                    bbox_xywh=bbox,
                    keypoints=kp_dict,
                )
            )

        annotations.append(
            ImageAnnotation(file_name=name, width=width, height=height, instances=instances)
        )

    return annotations, class_names


def parse_deeplabcut_csv(csv_path: Path) -> tuple[list[ImageAnnotation], dict[int, str]]:
    """Parse DeepLabCut CollectedData_<scorer>.csv (3-row header + coordinate rows)."""
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))

    if len(rows) < 4:
        raise ValueError(f"DeepLabCut CSV has fewer than 4 rows: {csv_path}")

    bodyparts_row = rows[1]
    coords_row = rows[2]

    # Identify leading index columns before coordinate pairs (x/y)
    start_col = 0
    for idx, c in enumerate(coords_row):
        if c.strip().lower() in {"x", "y"}:
            start_col = idx
            break

    annotations: list[ImageAnnotation] = []
    for row in rows[3:]:
        if not row or all(cell.strip() == "" for cell in row):
            continue
        raw_path = "/".join(cell.strip() for cell in row[:start_col] if cell.strip())
        file_name = Path(raw_path).name

        kp_values: dict[str, dict[str, float]] = {}
        for col_idx in range(start_col, len(row)):
            if col_idx >= len(bodyparts_row) or col_idx >= len(coords_row):
                continue
            bp = bodyparts_row[col_idx].strip()
            coord = coords_row[col_idx].strip().lower()
            canonical = NORMALIZED_KP_MAP.get(_norm_name(bp), bp)
            val_str = row[col_idx].strip()
            if val_str == "" or val_str.lower() == "nan":
                continue
            kp_values.setdefault(canonical, {})[coord] = float(val_str)

        kp_dict: dict[str, KeypointSample] = {}
        for kp_name, xy in kp_values.items():
            if "x" in xy and "y" in xy:
                kp_dict[kp_name] = KeypointSample(x=xy["x"], y=xy["y"], v=2)

        instances = [
            InstanceAnnotation(
                class_id=0,
                class_name="mosquito",
                bbox_xywh=None,
                keypoints=kp_dict,
            )
        ]
        annotations.append(
            ImageAnnotation(file_name=file_name, width=None, height=None, instances=instances)
        )

    return annotations, {0: "mosquito"}


def load_annotations(input_path: Path) -> tuple[list[ImageAnnotation], dict[int, str], str]:
    """Auto-detect export format by extension and parse annotations."""
    ext = input_path.suffix.lower()
    if ext == ".json":
        anns, classes = parse_coco_keypoints(input_path)
        return anns, classes, "coco_json"
    if ext == ".xml":
        anns, classes = parse_cvat_xml(input_path)
        return anns, classes, "cvat_xml"
    if ext == ".csv":
        anns, classes = parse_deeplabcut_csv(input_path)
        return anns, classes, "deeplabcut_csv"
    raise ValueError(f"Unsupported annotation export format: {input_path.suffix}")


def convert_and_validate(
    input_path: Path,
    images_dir: Path | None,
    output_dir: Path,
    scorer: str = "annotator",
    dlc_folder: str = "mosquito",
) -> dict[str, Any]:
    """Convert annotations to YOLO Pose + DeepLabCut and validate every image/keypoint."""
    annotations, class_names, source_format = load_annotations(input_path)

    yolo_labels_dir = output_dir / "yolo" / "labels"
    dlc_dir = output_dir / "deeplabcut"
    yolo_labels_dir.mkdir(parents=True, exist_ok=True)
    dlc_dir.mkdir(parents=True, exist_ok=True)

    # Discover images on disk to detect unannotated images
    disk_images: dict[str, Path] = {}
    if images_dir is not None and images_dir.exists():
        for p in sorted(images_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                disk_images[p.name] = p

    missing_image_sizes: list[str] = []
    unannotated_images: list[str] = []
    images_without_instances: list[str] = []
    missing_keypoints_issues: list[dict[str, Any]] = []
    out_of_bounds_issues: list[dict[str, Any]] = []
    outside_bbox_warnings: list[dict[str, Any]] = []
    inferred_bbox_images: list[str] = []
    multi_instance_dlc_warnings: list[str] = []

    occluded_count = 0
    complete_instances = 0
    total_instances = 0
    annotated_filenames: set[str] = set()

    dlc_rows: list[list[Any]] = []

    for img_ann in annotations:
        annotated_filenames.add(img_ann.file_name)
        width, height = img_ann.width, img_ann.height
        if width is None or height is None or width <= 0 or height <= 0:
            width, height = _resolve_image_size(img_ann.file_name, images_dir)

        if width is None or height is None or width <= 0 or height <= 0:
            missing_image_sizes.append(img_ann.file_name)
            continue

        if not img_ann.instances:
            images_without_instances.append(img_ann.file_name)

        yolo_lines: list[str] = []
        if len(img_ann.instances) > 1:
            multi_instance_dlc_warnings.append(img_ann.file_name)

        for inst_idx, inst in enumerate(img_ann.instances):
            total_instances += 1
            bbox = inst.bbox_xywh
            if bbox is None:
                bbox = _infer_bbox_from_keypoints(inst.keypoints, width, height)
                inst.bbox_inferred = True
                inferred_bbox_images.append(img_ann.file_name)

            bx, by, bw, bh = bbox
            if bx < 0 or by < 0 or (bx + bw) > width or (by + bh) > height or bw <= 0 or bh <= 0:
                out_of_bounds_issues.append(
                    {
                        "image": img_ann.file_name,
                        "instance": inst_idx,
                        "type": "bbox",
                        "bbox_xywh": [bx, by, bw, bh],
                        "image_size": [width, height],
                    }
                )

            cx = max(0.0, min(1.0, (bx + bw / 2.0) / width))
            cy = max(0.0, min(1.0, (by + bh / 2.0) / height))
            nw = max(0.0, min(1.0, bw / width))
            nh = max(0.0, min(1.0, bh / height))

            kp_tokens: list[str] = []
            missing_kps: list[str] = []

            for kp_name in KEYPOINTS:
                kp = inst.keypoints.get(kp_name)
                if kp is None or kp.v <= 0:
                    missing_kps.append(kp_name)
                    kp_tokens.extend(["0.000000", "0.000000", "0"])
                    continue

                if kp.v == 1:
                    occluded_count += 1

                if kp.x < 0 or kp.x >= width or kp.y < 0 or kp.y >= height:
                    out_of_bounds_issues.append(
                        {
                            "image": img_ann.file_name,
                            "instance": inst_idx,
                            "type": "keypoint",
                            "keypoint": kp_name,
                            "coords": [kp.x, kp.y],
                            "image_size": [width, height],
                        }
                    )

                if not inst.bbox_inferred and (
                    kp.x < bx or kp.x > (bx + bw) or kp.y < by or kp.y > (by + bh)
                ):
                    outside_bbox_warnings.append(
                        {
                            "image": img_ann.file_name,
                            "instance": inst_idx,
                            "keypoint": kp_name,
                            "coords": [kp.x, kp.y],
                            "bbox_xywh": [bx, by, bw, bh],
                        }
                    )

                nx = max(0.0, min(1.0, kp.x / width))
                ny = max(0.0, min(1.0, kp.y / height))
                kp_tokens.extend([f"{nx:.6f}", f"{ny:.6f}", str(kp.v)])

            if missing_kps:
                missing_keypoints_issues.append(
                    {
                        "image": img_ann.file_name,
                        "instance": inst_idx,
                        "missing_keypoints": missing_kps,
                    }
                )
            else:
                complete_instances += 1

            yolo_lines.append(
                f"{inst.class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f} " + " ".join(kp_tokens)
            )

            # DeepLabCut single-animal CSV uses primary instance (index 0) per image
            if inst_idx == 0:
                row_vals: list[Any] = ["labeled-data", dlc_folder, img_ann.file_name]
                for kp_name in KEYPOINTS:
                    kp = inst.keypoints.get(kp_name)
                    if kp is None or kp.v <= 0:
                        row_vals.extend(["", ""])
                    else:
                        row_vals.extend([round(kp.x, 3), round(kp.y, 3)])
                dlc_rows.append(row_vals)

        label_file = yolo_labels_dir / f"{Path(img_ann.file_name).stem}.txt"
        label_file.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

    # Identify disk images without annotations
    for disk_name in sorted(disk_images.keys()):
        if disk_name not in annotated_filenames:
            unannotated_images.append(disk_name)

    # Write YOLO metadata files
    classes_path = output_dir / "yolo" / "classes.txt"
    ordered_classes = [class_names[k] for k in sorted(class_names.keys())]
    classes_path.write_text("\n".join(ordered_classes) + "\n", encoding="utf-8")

    meta_path = output_dir / "yolo" / "keypoints_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "keypoints": KEYPOINTS,
                "kpt_shape": [len(KEYPOINTS), 3],
                "flip_idx": [0, 1, 2, 3],
                "skeleton_edges": SKELETON_EDGES,
                "classes": ordered_classes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Write DeepLabCut CollectedData_<scorer>.csv with 3-row MultiIndex header
    dlc_csv_path = dlc_dir / f"CollectedData_{scorer}.csv"
    header_scorer = ["scorer", "", ""] + [scorer] * (len(KEYPOINTS) * 2)
    header_bodyparts = ["bodyparts", "", ""] + [
        kp for kp in KEYPOINTS for _ in range(2)
    ]
    header_coords = ["coords", "", ""] + ["x", "y"] * len(KEYPOINTS)

    with dlc_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header_scorer)
        writer.writerow(header_bodyparts)
        writer.writerow(header_coords)
        writer.writerows(dlc_rows)

    is_valid = (
        len(unannotated_images) == 0
        and len(images_without_instances) == 0
        and len(missing_image_sizes) == 0
        and len(missing_keypoints_issues) == 0
        and len(out_of_bounds_issues) == 0
    )

    report = {
        "source_file": str(input_path),
        "source_format": source_format,
        "images_dir": str(images_dir) if images_dir else None,
        "disk_images_found": len(disk_images),
        "annotated_images_in_export": len(annotations),
        "total_instances": total_instances,
        "complete_instances": complete_instances,
        "occluded_keypoints_count": occluded_count,
        "validation_passed": is_valid,
        "issues": {
            "unannotated_images_count": len(unannotated_images),
            "unannotated_images": unannotated_images,
            "images_without_instances": images_without_instances,
            "missing_image_sizes": missing_image_sizes,
            "missing_keypoints_count": len(missing_keypoints_issues),
            "missing_keypoints": missing_keypoints_issues,
            "out_of_bounds_count": len(out_of_bounds_issues),
            "out_of_bounds": out_of_bounds_issues,
            "outside_bbox_warnings_count": len(outside_bbox_warnings),
            "outside_bbox_warnings": outside_bbox_warnings,
            "inferred_bbox_images": sorted(set(inferred_bbox_images)),
            "multi_instance_dlc_warnings": sorted(set(multi_instance_dlc_warnings)),
        },
        "outputs": {
            "yolo_labels_dir": str(yolo_labels_dir),
            "yolo_classes": str(classes_path),
            "yolo_keypoints_meta": str(meta_path),
            "deeplabcut_csv": str(dlc_csv_path),
        },
    }

    report_path = output_dir / "validation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert manual keypoint annotations to YOLO Pose & DeepLabCut formats and validate."
    )
    parser.add_argument("--input", type=Path, required=True, help="Path to exported .json, .xml, or .csv annotations.")
    parser.add_argument("--images-dir", type=Path, default=Path("data"), help="Directory containing source images.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/annotations"), help="Output directory.")
    parser.add_argument("--scorer", type=str, default="annotator", help="DeepLabCut scorer name.")
    parser.add_argument("--dlc-folder", type=str, default="mosquito", help="Subfolder name under labeled-data/.")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if validation finds issues.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = convert_and_validate(
        input_path=args.input,
        images_dir=args.images_dir,
        output_dir=args.output_dir,
        scorer=args.scorer,
        dlc_folder=args.dlc_folder,
    )
    print(json.dumps(report, indent=2))
    if args.strict and not report["validation_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
