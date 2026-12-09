"""Download a balanced real mosquito dataset subset from Hugging Face.

Source: `iloncka/mosquito-species-detection-dataset` (Culicidaelab, CC-BY-SA-4.0).
Saves original JPG images under `data/<species>/<filename>` alongside real
YOLO-format bounding box labels `<stem>.txt` (class_id cx cy w h).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import requests

DATASET_ID = "iloncka/mosquito-species-detection-dataset"
API_URL = "https://datasets-server.huggingface.co/rows"

# Target 4 distinct species at spaced offsets discovered from the dataset
DEFAULT_SPECIES_OFFSETS = {
    "Culiseta_annulata": 0,
    "Aedes_cinereus": 2500,
    "aedes_albopictus": 5000,
    "aedes_aegypti": 7500,
}


def _fetch_rows(offset: int, length: int, retries: int = 4) -> list[dict[str, Any]]:
    params = {
        "dataset": DATASET_ID,
        "config": "default",
        "split": "train",
        "offset": offset,
        "length": length,
    }
    for attempt in range(retries):
        resp = requests.get(API_URL, params=params, timeout=30)
        if resp.status_code == 200:
            return resp.json().get("rows", [])
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch rows at offset={offset}: HTTP {resp.status_code}")


def download_balanced_subset(
    data_dir: Path,
    per_species: int = 35,
    manifest_path: Path = Path("outputs/dataset_manifest.json"),
) -> dict[str, Any]:
    """Download `per_species` real images + bboxes per target species into `data_dir`."""
    data_dir.mkdir(parents=True, exist_ok=True)
    species_list = list(DEFAULT_SPECIES_OFFSETS.keys())
    class_to_id = {name: idx for idx, name in enumerate(species_list)}

    (data_dir / "classes.txt").write_text("\n".join(species_list) + "\n", encoding="utf-8")

    downloaded_counts: dict[str, int] = {s: 0 for s in species_list}
    manifest_records: list[dict[str, Any]] = []

    for species, start_offset in DEFAULT_SPECIES_OFFSETS.items():
        species_dir = data_dir / species
        species_dir.mkdir(parents=True, exist_ok=True)
        cls_id = class_to_id[species]

        offset = start_offset
        while downloaded_counts[species] < per_species and offset < start_offset + 300:
            rows = _fetch_rows(offset=offset, length=50)
            if not rows:
                break

            for item in rows:
                if downloaded_counts[species] >= per_species:
                    break
                row = item["row"]
                if row.get("label") != species:
                    continue

                img_meta = row["image"]
                img_url = img_meta["src"]
                width = float(img_meta["width"])
                height = float(img_meta["height"])
                filename = Path(row["filename"]).name
                if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    filename = f"{Path(filename).stem}.jpg"

                img_out = species_dir / filename
                lbl_out = species_dir / f"{Path(filename).stem}.txt"

                img_resp = requests.get(img_url, timeout=30)
                if img_resp.status_code != 200 or not img_resp.content:
                    continue
                img_out.write_bytes(img_resp.content)

                # Convert real xyxy bboxes to normalized YOLO bbox format
                yolo_lines: list[str] = []
                objects_obj = row.get("objects") or {}
                bboxes_list = objects_obj.get("bboxes") or []
                for box in bboxes_list:
                    if not box or len(box) != 4:
                        continue
                    x1, y1, x2, y2 = [float(v) for v in box]
                    x1 = max(0.0, min(width, x1))
                    y1 = max(0.0, min(height, y1))
                    x2 = max(x1, min(width, x2))
                    y2 = max(y1, min(height, y2))
                    bw = (x2 - x1) / width
                    bh = (y2 - y1) / height
                    cx = ((x1 + x2) / 2.0) / width
                    cy = ((y1 + y2) / 2.0) / height
                    if bw > 0 and bh > 0:
                        yolo_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

                if yolo_lines:
                    lbl_out.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
                downloaded_counts[species] += 1
                manifest_records.append(
                    {
                        "species": species,
                        "class_id": cls_id,
                        "file": str(img_out),
                        "label_file": str(lbl_out),
                        "width": int(width),
                        "height": int(height),
                        "bbox_count": len(yolo_lines),
                    }
                )
            offset += 50
            time.sleep(0.5)

    manifest = {
        "source_dataset": DATASET_ID,
        "license": "CC-BY-SA-4.0",
        "per_species_target": per_species,
        "downloaded_counts": downloaded_counts,
        "total_images": sum(downloaded_counts.values()),
        "records": manifest_records,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {k: v for k, v in manifest.items() if k != "records"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download balanced real mosquito subset from Hugging Face.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--per-species", type=int, default=35)
    parser.add_argument("--manifest", type=Path, default=Path("outputs/dataset_manifest.json"))
    args = parser.parse_args()

    summary = download_balanced_subset(args.data_dir, per_species=args.per_species, manifest_path=args.manifest)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
