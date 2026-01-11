"""Canny edge detection utilities."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve, gaussian_filter

# Sobel kernels
_SOBEL_X = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=float)
_SOBEL_Y = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=float)


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    """Ensure an image is 2D grayscale as float."""
    if image.ndim == 2:
        return image.astype(float, copy=False)
    if image.ndim == 3 and image.shape[2] >= 3:
        weights = np.array([0.2989, 0.5870, 0.1140])
        return np.dot(image[..., :3], weights).astype(float)
    raise ValueError("Expected 2D grayscale or 3-channel image")


def sobel_gradients(image: np.ndarray, sigma: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Sobel gradients for an image.

    Returns gradients in X and Y, gradient magnitude, and direction in radians.
    """
    grayscale = _to_grayscale(image)
    smoothed = gaussian_filter(grayscale, sigma=sigma)
    grad_x = convolve(smoothed, _SOBEL_X, mode="reflect")
    grad_y = convolve(smoothed, _SOBEL_Y, mode="reflect")
    magnitude = np.hypot(grad_x, grad_y)
    direction = np.arctan2(grad_y, grad_x)
    return grad_x, grad_y, magnitude, direction


def non_maximum_suppression(magnitude: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Suppress non-maximum pixels in the gradient direction."""
    rows, cols = magnitude.shape
    suppressed = np.zeros_like(magnitude)
    angle = (direction * 180.0 / np.pi) % 180.0

    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            q = 0.0
            r = 0.0

            if (0 <= angle[i, j] < 22.5) or (157.5 <= angle[i, j] <= 180):
                q = magnitude[i, j + 1]
                r = magnitude[i, j - 1]
            elif 22.5 <= angle[i, j] < 67.5:
                q = magnitude[i + 1, j - 1]
                r = magnitude[i - 1, j + 1]
            elif 67.5 <= angle[i, j] < 112.5:
                q = magnitude[i + 1, j]
                r = magnitude[i - 1, j]
            elif 112.5 <= angle[i, j] < 157.5:
                q = magnitude[i - 1, j - 1]
                r = magnitude[i + 1, j + 1]

            if magnitude[i, j] >= q and magnitude[i, j] >= r:
                suppressed[i, j] = magnitude[i, j]

    return suppressed


def hysteresis_threshold(image: np.ndarray, low_ratio: float, high_ratio: float) -> np.ndarray:
    """Apply double threshold and edge tracking by hysteresis."""
    high = image.max() * high_ratio
    low = image.max() * low_ratio

    strong_value = 255
    weak_value = 75

    result = np.zeros_like(image, dtype=np.uint8)

    strong = image >= high
    weak = (image >= low) & ~strong

    result[strong] = strong_value
    result[weak] = weak_value

    rows, cols = image.shape
    changes = True
    while changes:
        changes = False
        for i in range(1, rows - 1):
            for j in range(1, cols - 1):
                if result[i, j] != weak_value:
                    continue
                if np.any(result[i - 1 : i + 2, j - 1 : j + 2] == strong_value):
                    result[i, j] = strong_value
                    changes = True

    result[result != strong_value] = 0
    result[result == strong_value] = 1
    return result.astype(bool)


def canny_edges(image: np.ndarray, sigma: float = 1.0, low_ratio: float = 0.1, high_ratio: float = 0.2) -> np.ndarray:
    """Compute Canny edges for a grayscale or RGB image.

    Parameters
    ----------
    image: np.ndarray
        Grayscale or RGB image data.
    sigma: float
        Standard deviation for Gaussian smoothing.
    low_ratio: float
        Lower threshold ratio for hysteresis (0-1).
    high_ratio: float
        Upper threshold ratio for hysteresis (0-1).
    """
    if not (0.0 <= low_ratio <= high_ratio <= 1.0):
        raise ValueError("low_ratio must be <= high_ratio and both in [0, 1]")

    grad_x, grad_y, magnitude, direction = sobel_gradients(image, sigma=sigma)
    suppressed = non_maximum_suppression(magnitude, direction)
    edges = hysteresis_threshold(suppressed, low_ratio=low_ratio, high_ratio=high_ratio)
    return edges


__all__ = [
    "canny_edges",
    "sobel_gradients",
    "non_maximum_suppression",
    "hysteresis_threshold",
]
