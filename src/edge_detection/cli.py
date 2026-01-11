"""Command line interface for edge detection."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np

from .canny import canny_edges
from .hough import extract_lines, hough_transform, overlay_lines

try:  # Optional OpenCV for reading/writing
    import cv2
except ImportError:  # pragma: no cover - handled at runtime
    cv2 = None


def _require_cv2() -> None:
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required for file I/O and visualization")


def _load_image(path: Path, grayscale: bool) -> np.ndarray:
    _require_cv2()
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), flag)
    if image is None:
        raise FileNotFoundError(f"Could not read image at {path}")
    return image


def _save_image(path: Path, image: np.ndarray) -> None:
    _require_cv2()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise IOError(f"Failed to write image to {path}")


def _display_image(image: np.ndarray, title: str) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 6))
    cmap = "gray" if image.ndim == 2 or image.shape[2] == 1 else None
    plt.imshow(image, cmap=cmap)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def run_canny(args: argparse.Namespace) -> None:
    image = _load_image(Path(args.input), grayscale=True)
    edges = canny_edges(image, sigma=args.sigma, low_ratio=args.low, high_ratio=args.high)
    edge_image = (edges.astype(np.uint8)) * 255

    if args.output:
        _save_image(Path(args.output), edge_image)
    if args.show:
        _display_image(edge_image, title="Canny Edges")


def run_hough(args: argparse.Namespace) -> None:
    grayscale = _load_image(Path(args.input), grayscale=True)

    if args.skip_canny:
        edges = grayscale > 0
    else:
        edges = canny_edges(grayscale, sigma=args.sigma, low_ratio=args.low, high_ratio=args.high)

    accumulator, rhos, thetas = hough_transform(edges, theta_step=args.theta_step, rho_step=args.rho_step)
    lines = extract_lines(accumulator, rhos, thetas, threshold=args.threshold, max_lines=args.max_lines)

    if args.output:
        color_image = _load_image(Path(args.input), grayscale=False)
        overlay = overlay_lines(color_image, lines)
        _save_image(Path(args.output), overlay)

    if args.accumulator:
        Path(args.accumulator).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.accumulator, accumulator)

    if args.show:
        _display_image(accumulator, title="Hough Accumulator")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Edge detection utilities")
    subparsers = parser.add_subparsers(dest="command", required=True)

    canny_parser = subparsers.add_parser("canny", help="Run Canny edge detection")
    canny_parser.add_argument("input", help="Path to input image")
    canny_parser.add_argument("--output", help="Path to save edge image")
    canny_parser.add_argument("--sigma", type=float, default=1.0, help="Gaussian sigma for smoothing")
    canny_parser.add_argument("--low", type=float, default=0.1, help="Low threshold ratio (0-1)")
    canny_parser.add_argument("--high", type=float, default=0.2, help="High threshold ratio (0-1)")
    canny_parser.add_argument("--show", action="store_true", help="Display the resulting edges")
    canny_parser.set_defaults(func=run_canny)

    hough_parser = subparsers.add_parser("hough", help="Run Hough transform for lines")
    hough_parser.add_argument("input", help="Path to input image")
    hough_parser.add_argument("--output", help="Path to save image with detected lines")
    hough_parser.add_argument("--accumulator", help="Path to save accumulator as .npy")
    hough_parser.add_argument("--sigma", type=float, default=1.0, help="Gaussian sigma for smoothing")
    hough_parser.add_argument("--low", type=float, default=0.1, help="Low threshold ratio (0-1)")
    hough_parser.add_argument("--high", type=float, default=0.2, help="High threshold ratio (0-1)")
    hough_parser.add_argument("--theta-step", type=float, default=1.0, help="Theta step in degrees")
    hough_parser.add_argument("--rho-step", type=float, default=1.0, help="Rho step in pixels")
    hough_parser.add_argument("--threshold", type=int, default=50, help="Minimum votes to keep a line")
    hough_parser.add_argument("--max-lines", type=int, help="Maximum lines to keep")
    hough_parser.add_argument("--skip-canny", action="store_true", help="Treat input as binary edges")
    hough_parser.add_argument("--show", action="store_true", help="Display accumulator heatmap")
    hough_parser.set_defaults(func=run_hough)

    return parser


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


__all__ = ["build_parser", "main", "run_canny", "run_hough"]
