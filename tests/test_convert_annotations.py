"""Unit tests for Stage 3 annotation converter & validator."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from src.convert_annotations import KEYPOINTS, convert_and_validate


def _write_dummy_image(path: Path, width: int = 200, height: int = 100) -> None:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.imwrite(str(path), img)


def test_coco_conversion_valid(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    img_dir.mkdir()
    _write_dummy_image(img_dir / "img1.png", 200, 100)

    coco = {
        "images": [{"id": 1, "file_name": "img1.png", "width": 200, "height": 100}],
        "categories": [{"id": 1, "name": "mosquito", "keypoints": KEYPOINTS}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [20, 10, 140, 80],
                "keypoints": [
                    40, 50, 2,
                    80, 50, 2,
                    110, 50, 1,
                    150, 50, 2,
                ],
            }
        ],
    }
    coco_path = tmp_path / "annotations.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    report = convert_and_validate(coco_path, img_dir, out_dir)
    assert report["validation_passed"] is True
    assert report["complete_instances"] == 1
    assert report["occluded_keypoints_count"] == 1

    yolo_txt = (out_dir / "yolo" / "labels" / "img1.txt").read_text(encoding="utf-8").strip().split()
    assert len(yolo_txt) == 5 + 4 * 3
    assert yolo_txt[0] == "0"

    with (out_dir / "deeplabcut" / "CollectedData_annotator.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 4
    assert rows[1][3:] == [kp for kp in KEYPOINTS for _ in range(2)]


def test_cvat_xml_detects_missing_and_out_of_bounds(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    img_dir.mkdir()
    _write_dummy_image(img_dir / "a.png", 100, 100)
    _write_dummy_image(img_dir / "b.png", 100, 100)  # unannotated

    xml_content = """<annotations>
      <image id="0" name="a.png" width="100" height="100">
        <box label="mosquito" xtl="10" ytl="10" xbr="90" ybr="90" />
        <skeleton label="mosquito">
          <points label="Head Center" points="20,50" occluded="0" outside="0" />
          <points label="Thorax Center" points="50,50" occluded="0" outside="0" />
          <points label="Abdomen Base" points="120,50" occluded="0" outside="0" />
        </skeleton>
      </image>
    </annotations>"""
    xml_path = tmp_path / "cvat.xml"
    xml_path.write_text(xml_content, encoding="utf-8")

    report = convert_and_validate(xml_path, img_dir, out_dir)
    assert report["validation_passed"] is False
    assert report["issues"]["unannotated_images"] == ["b.png"]
    assert report["issues"]["missing_keypoints_count"] == 1
    assert report["issues"]["missing_keypoints"][0]["missing_keypoints"] == ["Abdomen Tip"]
    assert report["issues"]["out_of_bounds_count"] == 1


def test_deeplabcut_csv_roundtrip(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    out_dir = tmp_path / "out"
    img_dir.mkdir()
    _write_dummy_image(img_dir / "frame1.png", 160, 120)

    csv_path = tmp_path / "CollectedData_user.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scorer", "", ""] + ["user"] * 8)
        w.writerow(["bodyparts", "", ""] + [kp for kp in KEYPOINTS for _ in range(2)])
        w.writerow(["coords", "", ""] + ["x", "y"] * 4)
        w.writerow(["labeled-data", "mosquito", "frame1.png", 20, 60, 60, 60, 100, 60, 140, 60])

    report = convert_and_validate(csv_path, img_dir, out_dir, scorer="user")
    assert report["validation_passed"] is True
    assert report["complete_instances"] == 1
    assert (out_dir / "yolo" / "labels" / "frame1.txt").exists()
