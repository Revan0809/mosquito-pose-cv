# Mosquito Keypoint Labeling Guidelines (Stage 3)

These guidelines define the 4 body keypoints used for pose estimation (YOLO Pose & DeepLabCut). Keeping annotations consistent across images is the most important factor for model accuracy.

---

## 1. Keypoint Definitions (Exact Order)

| Index | Keypoint Name | Where to Place the Point |
|---|---|---|
| 1 | **Head Center** | Center of the head capsule (between the compound eyes, behind the proboscis/antennae base). Do **not** place it on the tip of the proboscis. |
| 2 | **Thorax Center** | Center of the dorsal thorax (scutum/mesothorax — the thick middle body segment where wings and legs attach). |
| 3 | **Abdomen Base** | Junction where the thorax meets the first abdominal segment (the narrow waist between thorax and abdomen). |
| 4 | **Abdomen Tip** | Posterior tip of the last visible abdominal segment (exclude extended cerci/appendages only if blurred; otherwise mark the end of the abdomen). |

### Skeleton Connections
1. `Head Center` → `Thorax Center`
2. `Thorax Center` → `Abdomen Base`
3. `Abdomen Base` → `Abdomen Tip`

---

## 2. Bounding Box Rule (for YOLO Pose)

- Draw a tight bounding box around the **whole visible mosquito** (including legs and wings if clearly attached, or consistently around the body + legs — **never** cut off the 4 keypoints outside the box).
- Every labeled keypoint must lie **inside** both the image boundaries (`0 <= x < width`, `0 <= y < height`) and its bounding box.
- In CVAT, if you use a **Skeleton** label, the bounding box is automatically tracked or can be exported directly via COCO Keypoints / CVAT XML. If annotating boxes separately, ensure each mosquito has one `mosquito` box and one `mosquito` skeleton.

---

## 3. Handling Occluded or Missing Points

- **Partially occluded (you can infer the exact spot from neighboring anatomy, e.g., a leg crosses over the thorax):**
  - Place the keypoint at your best anatomical estimate.
  - Mark it as **occluded** in CVAT (`occluded` toggle / `v = 1` in COCO & YOLO Pose).
- **Completely hidden, blurry beyond recognition, or cropped outside the image frame:**
  - Do **not** guess blindly.
  - In **CVAT**: leave that sub-point unplaced or mark its outside/occluded flag (`v = 0` in COCO/YOLO).
  - In **DeepLabCut**: skip clicking that bodypart so it remains `NaN` in `CollectedData_<scorer>.csv`.
- Note: Our validation script (`src/convert_annotations.py`) will flag any image missing keypoints so you can double-check whether it was an accidental miss or a genuine occlusion.

---

## 4. Recommended Setup & Export Steps

### Option A: CVAT (Recommended for Images)
1. Create a new CVAT project and switch the label editor to **Raw** (JSON), then paste `outputs/annotation_config/cvat_mosquito_labels.json` (or use **Setup Skeleton** in the UI to add the 4 points above and connect them in order).
2. Upload your images from `data/` (do not modify originals).
3. Annotate all mosquitoes in each image.
4. Export annotations using **COCO Keypoints 1.0** (`.json`) or **CVAT for images 1.1** (`.xml`), and save the exported file to `outputs/annotations_export/` (e.g., `outputs/annotations_export/annotations.json` or `annotations.xml`).

### Option B: DeepLabCut GUI
1. Initialize a DLC project using `outputs/annotation_config/dlc_config_template.yaml` as reference for `bodyparts` and `skeleton`.
2. Label frames with `deeplabcut.label_frames(config_path)` to generate `CollectedData_<scorer>.csv`.

---

## 5. Converting & Validating After Labeling

Once your manual export is ready, run:

```bash
python src/convert_annotations.py \
  --input path/to/your_export.json \
  --images-dir data \
  --output-dir outputs/annotations
```

This converts your annotations to both **YOLO Pose** (`.txt`) and **DeepLabCut** (`CollectedData_<scorer>.csv`) formats and writes a validation report checking for missing keypoints and out-of-bounds coordinates.
