"""Unit tests for Stage 2 preprocessing pipeline."""

from pathlib import Path

import cv2
import numpy as np

from src.preprocess import (
    PreprocessConfig,
    apply_clahe,
    apply_threshold,
    convert_color_spaces,
    denoise_image,
    detect_edges,
    process_single_image,
    resize_image,
    run_pipeline,
)


def _dummy_bgr(width: int = 120, height: int = 80) -> np.ndarray:
    img = np.full((height, width, 3), 200, dtype=np.uint8)
    cv2.ellipse(img, (width // 2, height // 2), (30, 12), 20, 0, 360, (40, 40, 40), -1)
    return img


def test_resize_preserves_aspect_ratio() -> None:
    img = _dummy_bgr(120, 80)
    out = resize_image(img, 64, 64, keep_aspect_ratio=True)
    assert out.shape == (64, 64, 3)


def test_denoise_methods() -> None:
    img = _dummy_bgr()
    for method in ("gaussian", "median", "bilateral", "nlmeans"):
        out = denoise_image(img, method=method, kernel_size=5)
        assert out.shape == img.shape


def test_clahe_and_color_spaces() -> None:
    img = _dummy_bgr()
    enhanced = apply_clahe(img, clip_limit=2.0, tile_grid=(4, 4))
    assert enhanced.shape == img.shape

    spaces = convert_color_spaces(enhanced, ["rgb", "hsv", "gray"])
    assert set(spaces.keys()) == {"rgb", "hsv", "gray"}
    assert spaces["gray"].ndim == 2
    assert spaces["rgb"].shape == img.shape
    assert spaces["hsv"].shape == img.shape


def test_threshold_and_edges() -> None:
    img = _dummy_bgr()
    for method in ("otsu", "adaptive_gaussian", "adaptive_mean", "binary"):
        mask = apply_threshold(img, method=method)
        assert mask.shape == img.shape[:2]

    for edge_method in ("canny", "sobel", "laplacian"):
        edges = detect_edges(img, method=edge_method)
        assert edges.shape == img.shape[:2]


def test_run_pipeline_in_temp_dir(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    cv2.imwrite(str(in_dir / "sample.png"), _dummy_bgr())

    cfg = PreprocessConfig(
        input_dir=str(in_dir),
        output_dir=str(out_dir),
        target_width=64,
        target_height=64,
    )
    report = run_pipeline(cfg)
    assert report["total_images_found"] == 1
    assert report["processed_count"] == 1
    assert report["comparisons_saved"] == 1
    assert (out_dir / "comparisons" / "sample_comparison.png").exists()
    assert (out_dir / "final" / "sample.png").exists()
    assert (out_dir / "stage2_preprocess_report.json").exists()


def test_config_from_yaml() -> None:
    cfg = PreprocessConfig.from_yaml(Path("src/preprocess_config.yaml"))
    assert cfg.target_width == 640
    assert cfg.denoise_method == "bilateral"
