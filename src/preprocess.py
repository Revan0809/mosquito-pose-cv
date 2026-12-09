"""Stage 2: Configurable OpenCV preprocessing pipeline for mosquito images.

Implements configurable steps:
- Resize (direct or aspect-ratio preserving letterbox)
- Denoising (Gaussian, median, bilateral, or Non-Local Means)
- Contrast enhancement (CLAHE on LAB L-channel or grayscale)
- Colour space conversions/tests (RGB, HSV, Grayscale)
- Thresholding (Otsu, adaptive mean/Gaussian, binary)
- Edge detection (Canny, Sobel, Laplacian)

Saves processed outputs under `outputs/preprocessed/` and before/after
comparison grids under `outputs/preprocessed/comparisons/`.
Original files in `data/` are never modified.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class PreprocessConfig:
    """Configuration for all Stage 2 preprocessing steps."""

    input_dir: str = "data"
    output_dir: str = "outputs/preprocessed"

    # Step 1: Resize
    enable_resize: bool = True
    target_width: int = 640
    target_height: int = 640
    keep_aspect_ratio: bool = True
    pad_color: tuple[int, int, int] = (114, 114, 114)

    # Step 2: Denoising
    enable_denoise: bool = True
    denoise_method: str = "bilateral"  # gaussian | median | bilateral | nlmeans
    denoise_kernel: int = 5
    bilateral_sigma_color: float = 50.0
    bilateral_sigma_space: float = 50.0
    nlmeans_h: float = 10.0

    # Step 3: Contrast enhancement (CLAHE)
    enable_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: tuple[int, int] = (8, 8)

    # Step 4: Colour space tests
    enable_color_spaces: bool = True
    color_spaces: list[str] = field(default_factory=lambda: ["rgb", "hsv", "gray"])

    # Step 5: Thresholding
    enable_threshold: bool = True
    threshold_method: str = "otsu"  # otsu | adaptive_gaussian | adaptive_mean | binary
    threshold_value: int = 127
    adaptive_block_size: int = 15
    adaptive_c: int = 4
    threshold_invert: bool = False

    # Step 6: Edge detection
    enable_edges: bool = True
    edge_method: str = "canny"  # canny | sobel | laplacian
    canny_low: int = 50
    canny_high: int = 150
    edge_kernel: int = 3

    # Output controls
    save_intermediate: bool = True
    save_comparisons: bool = True
    max_comparisons: int = 12

    @classmethod
    def from_yaml(cls, path: Path) -> PreprocessConfig:
        """Load configuration overrides from a YAML file."""
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        if "pad_color" in filtered:
            filtered["pad_color"] = tuple(filtered["pad_color"])
        if "clahe_tile_grid" in filtered:
            filtered["clahe_tile_grid"] = tuple(filtered["clahe_tile_grid"])
        return cls(**filtered)


def _ensure_odd(value: int, minimum: int = 3) -> int:
    """Clamp kernel/block size to an odd integer >= `minimum`."""
    value = max(minimum, int(value))
    return value if value % 2 == 1 else value + 1


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Return a single-channel grayscale image from BGR or grayscale input."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def resize_image(
    image: np.ndarray,
    width: int,
    height: int,
    keep_aspect_ratio: bool = True,
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> np.ndarray:
    """Resize image to (width, height), optionally letterboxing to preserve shape."""
    src_h, src_w = image.shape[:2]
    if not keep_aspect_ratio:
        interp = cv2.INTER_AREA if (width < src_w or height < src_h) else cv2.INTER_LINEAR
        return cv2.resize(image, (width, height), interpolation=interp)

    scale = min(width / src_w, height / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    pad_w = width - new_w
    pad_h = height - new_h
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left

    border_val = pad_color[0] if image.ndim == 2 else pad_color
    return cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=border_val
    )


def denoise_image(
    image: np.ndarray,
    method: str = "bilateral",
    kernel_size: int = 5,
    sigma_color: float = 50.0,
    sigma_space: float = 50.0,
    nlmeans_h: float = 10.0,
) -> np.ndarray:
    """Apply configurable noise reduction to BGR or grayscale image."""
    method = method.lower()
    k = _ensure_odd(kernel_size, minimum=3)

    if method == "gaussian":
        return cv2.GaussianBlur(image, (k, k), 0)
    if method == "median":
        return cv2.medianBlur(image, k)
    if method == "bilateral":
        return cv2.bilateralFilter(image, d=k, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    if method == "nlmeans":
        if image.ndim == 2:
            return cv2.fastNlMeansDenoising(image, None, h=nlmeans_h)
        return cv2.fastNlMeansDenoisingColored(image, None, h=nlmeans_h, hColor=nlmeans_h)
    raise ValueError(f"Unsupported denoise_method: {method}")


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance local contrast using CLAHE (on LAB L-channel for color images)."""
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid))
    if image.ndim == 2:
        return clahe.apply(image)

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_enhanced = clahe.apply(l_chan)
    merged = cv2.merge((l_enhanced, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def convert_color_spaces(
    image: np.ndarray,
    spaces: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Convert BGR image into requested colour spaces (rgb, hsv, gray)."""
    requested = [s.lower() for s in (spaces or ["rgb", "hsv", "gray"])]
    bgr = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    results: dict[str, np.ndarray] = {}

    for space in requested:
        if space == "rgb":
            results["rgb"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        elif space == "hsv":
            results["hsv"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        elif space == "gray":
            results["gray"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError(f"Unsupported colour space: {space}")
    return results


def apply_threshold(
    image: np.ndarray,
    method: str = "otsu",
    thresh_value: int = 127,
    block_size: int = 15,
    c_val: int = 4,
    invert: bool = False,
) -> np.ndarray:
    """Produce a binary foreground/background mask from grayscale intensity."""
    gray = _to_gray(image)
    method = method.lower()
    thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY

    if method == "otsu":
        _, mask = cv2.threshold(gray, 0, 255, thresh_type | cv2.THRESH_OTSU)
        return mask
    if method == "binary":
        _, mask = cv2.threshold(gray, int(thresh_value), 255, thresh_type)
        return mask
    if method == "adaptive_gaussian":
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresh_type, _ensure_odd(block_size), c_val
        )
    if method == "adaptive_mean":
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, thresh_type, _ensure_odd(block_size), c_val
        )
    raise ValueError(f"Unsupported threshold_method: {method}")


def detect_edges(
    image: np.ndarray,
    method: str = "canny",
    canny_low: int = 50,
    canny_high: int = 150,
    kernel_size: int = 3,
) -> np.ndarray:
    """Detect structural edges using Canny, Sobel, or Laplacian."""
    gray = _to_gray(image)
    method = method.lower()
    k = _ensure_odd(kernel_size, minimum=1)

    if method == "canny":
        return cv2.Canny(gray, int(canny_low), int(canny_high))
    if method == "sobel":
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
        mag = cv2.magnitude(grad_x, grad_y)
        return np.clip(mag, 0, 255).astype(np.uint8)
    if method == "laplacian":
        lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=k)
        return np.clip(np.abs(lap), 0, 255).astype(np.uint8)
    raise ValueError(f"Unsupported edge_method: {method}")


def _to_display_rgb(image: np.ndarray, is_rgb: bool = False) -> np.ndarray:
    """Normalize an OpenCV image to RGB for matplotlib visualization."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if is_rgb:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_comparison_panel(
    panels: list[tuple[str, np.ndarray, bool]],
    output_path: Path,
    title: str,
) -> None:
    """Save a multi-panel before/after comparison figure."""
    count = len(panels)
    cols = min(3, count)
    rows = (count + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.0 * rows))
    axes_list = np.atleast_1d(axes).flatten()

    for idx, ax in enumerate(axes_list):
        ax.axis("off")
        if idx >= count:
            continue
        label, img, is_rgb = panels[idx]
        ax.imshow(_to_display_rgb(img, is_rgb=is_rgb))
        ax.set_title(label, fontsize=10)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def process_single_image(
    image: np.ndarray,
    config: PreprocessConfig,
) -> tuple[dict[str, np.ndarray], list[tuple[str, np.ndarray, bool]]]:
    """Run enabled preprocessing steps on one BGR image.

    Returns:
        outputs: mapping from step name to resulting array
        panels: ordered (title, array, is_rgb) tuples for comparison plots
    """
    outputs: dict[str, np.ndarray] = {}
    panels: list[tuple[str, np.ndarray, bool]] = [("Original", image.copy(), False)]
    current = image.copy()

    if config.enable_resize:
        current = resize_image(
            current,
            width=config.target_width,
            height=config.target_height,
            keep_aspect_ratio=config.keep_aspect_ratio,
            pad_color=config.pad_color,
        )
        outputs["resized"] = current
        panels.append((f"Resized ({config.target_width}x{config.target_height})", current, False))

    if config.enable_denoise:
        current = denoise_image(
            current,
            method=config.denoise_method,
            kernel_size=config.denoise_kernel,
            sigma_color=config.bilateral_sigma_color,
            sigma_space=config.bilateral_sigma_space,
            nlmeans_h=config.nlmeans_h,
        )
        outputs["denoised"] = current
        panels.append((f"Denoised ({config.denoise_method})", current, False))

    if config.enable_clahe:
        current = apply_clahe(
            current,
            clip_limit=config.clahe_clip_limit,
            tile_grid=config.clahe_tile_grid,
        )
        outputs["clahe"] = current
        panels.append((f"CLAHE (clip={config.clahe_clip_limit})", current, False))

    if config.enable_color_spaces:
        spaces = convert_color_spaces(current, config.color_spaces)
        for name, converted in spaces.items():
            outputs[f"color_{name}"] = converted
            if name == "hsv":
                panels.append(("HSV (false-color H,S,V)", converted, True))
            elif name == "rgb":
                panels.append(("RGB", converted, True))
            else:
                panels.append(("Grayscale", converted, False))

    if config.enable_threshold:
        mask = apply_threshold(
            current,
            method=config.threshold_method,
            thresh_value=config.threshold_value,
            block_size=config.adaptive_block_size,
            c_val=config.adaptive_c,
            invert=config.threshold_invert,
        )
        outputs["threshold"] = mask
        panels.append((f"Threshold ({config.threshold_method})", mask, False))

    if config.enable_edges:
        edges = detect_edges(
            current,
            method=config.edge_method,
            canny_low=config.canny_low,
            canny_high=config.canny_high,
            kernel_size=config.edge_kernel,
        )
        outputs["edges"] = edges
        panels.append((f"Edges ({config.edge_method})", edges, False))

    outputs["final"] = current
    return outputs, panels


def collect_images(input_dir: Path) -> list[Path]:
    """Collect image paths under `input_dir` without modifying them."""
    if not input_dir.exists():
        return []
    return sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def run_pipeline(config: PreprocessConfig) -> dict[str, Any]:
    """Run the configurable preprocessing pipeline across all images in `input_dir`."""
    input_dir = Path(config.input_dir)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = collect_images(input_dir)
    processed_count = 0
    failed_files: list[str] = []
    comparisons_saved = 0

    for img_path in image_paths:
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            failed_files.append(str(img_path))
            continue

        rel = img_path.relative_to(input_dir)
        outputs, panels = process_single_image(img, config)

        if config.save_intermediate:
            for step_name, arr in outputs.items():
                step_out = output_dir / step_name / rel.with_suffix(".png")
                step_out.parent.mkdir(parents=True, exist_ok=True)
                # Convert RGB back to BGR before cv2.imwrite so saved PNG colors are accurate
                to_write = (
                    cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                    if step_name == "color_rgb"
                    else arr
                )
                cv2.imwrite(str(step_out), to_write)
        else:
            final_out = output_dir / "final" / rel.with_suffix(".png")
            final_out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(final_out), outputs["final"])

        if config.save_comparisons and comparisons_saved < config.max_comparisons:
            comp_out = output_dir / "comparisons" / rel.with_name(f"{img_path.stem}_comparison.png")
            save_comparison_panel(panels, comp_out, title=f"Preprocessing: {rel}")
            comparisons_saved += 1

        processed_count += 1

    report = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "total_images_found": len(image_paths),
        "processed_count": processed_count,
        "failed_count": len(failed_files),
        "failed_files": failed_files[:20],
        "comparisons_saved": comparisons_saved,
        "config": asdict(config),
    }

    report_path = output_dir / "stage2_preprocess_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2: Configurable mosquito image preprocessing.")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config file.")
    parser.add_argument("--input-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--no-aspect", action="store_true", help="Disable aspect-ratio letterboxing.")
    parser.add_argument("--denoise", choices=["gaussian", "median", "bilateral", "nlmeans"], default=None)
    parser.add_argument("--no-denoise", action="store_true")
    parser.add_argument("--no-clahe", action="store_true")
    parser.add_argument("--clahe-clip", type=float, default=None)
    parser.add_argument("--threshold", choices=["otsu", "adaptive_gaussian", "adaptive_mean", "binary"], default=None)
    parser.add_argument("--no-threshold", action="store_true")
    parser.add_argument("--edges", choices=["canny", "sobel", "laplacian"], default=None)
    parser.add_argument("--no-edges", action="store_true")
    parser.add_argument("--max-comparisons", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PreprocessConfig.from_yaml(args.config) if args.config else PreprocessConfig()

    if args.input_dir is not None:
        config.input_dir = args.input_dir
    if args.output_dir is not None:
        config.output_dir = args.output_dir
    if args.width is not None:
        config.target_width = args.width
    if args.height is not None:
        config.target_height = args.height
    if args.no_aspect:
        config.keep_aspect_ratio = False
    if args.denoise is not None:
        config.denoise_method = args.denoise
    if args.no_denoise:
        config.enable_denoise = False
    if args.no_clahe:
        config.enable_clahe = False
    if args.clahe_clip is not None:
        config.clahe_clip_limit = args.clahe_clip
    if args.threshold is not None:
        config.threshold_method = args.threshold
    if args.no_threshold:
        config.enable_threshold = False
    if args.edges is not None:
        config.edge_method = args.edges
    if args.no_edges:
        config.enable_edges = False
    if args.max_comparisons is not None:
        config.max_comparisons = args.max_comparisons

    report = run_pipeline(config)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
