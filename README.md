# Mosquito Computer Vision Project

Computer vision pipeline for mosquito preprocessing, keypoint annotation, pose estimation, tracking/feature extraction, and ML analysis.

## Project Structure

```text
Mosquito/
├── data/          # Original dataset (read-only; never modified)
├── src/           # Python source modules
├── outputs/       # Generated plots, preprocessed images, reports, and models
├── notebooks/     # Jupyter notebooks (e.g., Colab/Kaggle GPU training)
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Stages

1. **Stage 1 — Dataset inspection & setup**: Inspect `data/`, validate readability, check labels/class balance, and save sample grid (`outputs/samples.png`).
2. **Stage 2 — Preprocessing**: Configurable OpenCV pipeline (`src/preprocess.py`).
3. **Stage 3 — Annotation preparation**: Keypoint labeling config, guidelines, and conversion (`src/convert_annotations.py`).
4. **Stage 4 — Pose estimation**: Train/val split, YOLO Pose (and optional DeepLabCut) training.
5. **Stage 5 — Tracking & feature extraction**: Lucas-Kanade optical flow, CSRT tracking, and geometric features (if video is available).
6. **Stage 6 — ML analysis & evaluation**: Random Forest, SVM, PCA, and evaluation metrics.
