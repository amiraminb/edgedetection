"""Hough transform for line detection."""

from __future__ import annotations

import numpy as np


def hough_transform(
    edges: np.ndarray,
    theta_step: float = 1.0,
    rho_step: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the Hough accumulator for binary edges.

    Returns the accumulator matrix along with the rho and theta arrays.
    """
    if edges.ndim != 2:
        raise ValueError("Hough transform expects a 2D edge map")

    edges = edges.astype(bool)
    height, width = edges.shape
    thetas = np.deg2rad(np.arange(-90.0, 90.0, theta_step))
    diag_len = np.hypot(height, width)
    rhos = np.arange(-diag_len, diag_len + rho_step, rho_step)

    accumulator = np.zeros((len(rhos), len(thetas)), dtype=np.uint64)
    y_idxs, x_idxs = np.nonzero(edges)

    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    theta_indices = np.arange(len(thetas))

    for x, y in zip(x_idxs, y_idxs):
        rho_values = x * cos_t + y * sin_t
        rho_indices = np.round((rho_values - rhos[0]) / rho_step).astype(int)
        valid = (rho_indices >= 0) & (rho_indices < len(rhos))
        accumulator[rho_indices[valid], theta_indices[valid]] += 1

    return accumulator, rhos, thetas


def extract_lines(
    accumulator: np.ndarray,
    rhos: np.ndarray,
    thetas: np.ndarray,
    threshold: int,
    max_lines: int | None = None,
) -> list[tuple[float, float, int]]:
    """Extract lines (rho, theta, votes) above a vote threshold."""
    lines: list[tuple[float, float, int]] = []
    rho_indices, theta_indices = np.where(accumulator >= threshold)
    for rho_idx, theta_idx in zip(rho_indices, theta_indices):
        votes = int(accumulator[rho_idx, theta_idx])
        lines.append((float(rhos[rho_idx]), float(thetas[theta_idx]), votes))

    lines.sort(key=lambda item: item[2], reverse=True)
    if max_lines is not None:
        lines = lines[:max_lines]
    return lines


def overlay_lines(
    image: np.ndarray,
    lines: list[tuple[float, float, int]],
    color: tuple[int, int, int] = (50, 50, 200),
    thickness: int = 2,
) -> np.ndarray:
    """Overlay detected lines on an image.

    Requires OpenCV at runtime.
    """
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - handled in tests
        raise RuntimeError("OpenCV is required to draw lines") from exc

    output = image.copy()
    if output.ndim == 2:
        output = cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)

    for rho, theta, _votes in lines:
        a = np.cos(theta)
        b = np.sin(theta)
        x0 = a * rho
        y0 = b * rho
        x1 = int(x0 + 1000 * (-b))
        y1 = int(y0 + 1000 * (a))
        x2 = int(x0 - 1000 * (-b))
        y2 = int(y0 - 1000 * (a))
        cv2.line(output, (x1, y1), (x2, y2), color, thickness)

    return output


__all__ = ["hough_transform", "extract_lines", "overlay_lines"]
