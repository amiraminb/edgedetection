import numpy as np

from edge_detection.canny import canny_edges, hysteresis_threshold
from edge_detection.hough import hough_transform


def test_hysteresis_connects_adjacent_weaks():
    magnitude = np.zeros((5, 5), dtype=float)
    magnitude[2, 2] = 10.0  # strong
    magnitude[2, 1] = 6.0   # weak, connected to strong
    magnitude[0, 0] = 6.0   # weak, isolated

    edges = hysteresis_threshold(magnitude, low_ratio=0.4, high_ratio=0.8)

    assert edges[2, 2]
    assert edges[2, 1]  # pulled in by strong neighbor
    assert not edges[0, 0]


def test_canny_detects_vertical_edge():
    image = np.zeros((5, 5), dtype=float)
    image[:, 2:] = 255.0

    edges = canny_edges(image, sigma=0.0, low_ratio=0.2, high_ratio=0.4)

    # Expect an edge along the boundary column
    assert edges.shape == image.shape
    assert edges.sum() >= 5
    assert np.any(edges[:, 2])


def test_hough_detects_vertical_line():
    edges = np.zeros((6, 6), dtype=bool)
    edges[:, 2] = True

    accumulator, rhos, thetas = hough_transform(edges, theta_step=1.0, rho_step=1.0)
    rho_idx, theta_idx = np.unravel_index(np.argmax(accumulator), accumulator.shape)

    assert np.isclose(thetas[theta_idx], 0.0, atol=np.deg2rad(1.0))
    assert np.isclose(rhos[rho_idx], 2.0, atol=1.0)
    assert accumulator[rho_idx, theta_idx] >= edges.shape[0]
