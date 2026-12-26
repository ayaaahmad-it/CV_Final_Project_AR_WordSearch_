from __future__ import annotations

from typing import Tuple

import numpy as np


def neighbour_stats(centers: np.ndarray, radius_factor: float = 2.3,
                    min_radius: float = 8.0) -> Tuple[float, np.ndarray]:
    pts = np.asarray(centers, np.float32).reshape(-1, 2)
    n = len(pts)
    if n < 2:
        return min_radius, np.zeros(n, np.int32)
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    nn = float(np.median(d.min(axis=1)))
    radius = max(nn * radius_factor, min_radius)
    counts = (d <= radius).sum(axis=1).astype(np.int32) + 1
    return nn, counts


def dense_core_points(centers: np.ndarray, radius_factor: float = 2.3,
                      percentile: float = 35.0, min_points: int = 15
                      ) -> Tuple[np.ndarray, float]:
    pts = np.asarray(centers, np.float32).reshape(-1, 2)
    if len(pts) < min_points:
        return pts, 20.0
    nn, counts = neighbour_stats(pts, radius_factor=radius_factor)
    thresh = max(4, int(np.percentile(counts, percentile)))
    dense = pts[counts >= thresh]
    if len(dense) < min_points:
        dense = pts
    return dense, nn
