from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .binarize import binarize_rectified
from .corners import order_corners

MIN_CELLS, MAX_CELLS = 6, 18
TRIAL_SIZE = 400
CENTER_TOL = 0.25


@dataclass
class LatticeFit:
    score: float = 0.0
    rows: int = 0
    cols: int = 0
    fit: float = 0.0
    occupancy: float = 0.0
    letters: int = 0

    @property
    def is_grid(self) -> bool:
        return (self.score >= 30.0 and self.fit >= 0.6 and self.occupancy >= 0.6
                and MIN_CELLS <= self.rows <= MAX_CELLS
                and MIN_CELLS <= self.cols <= MAX_CELLS)


def _unit_square(size: int) -> np.ndarray:
    return np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], np.float32)


def _letter_components(binary: np.ndarray) -> Tuple[np.ndarray, float]:
    size = binary.shape[0]
    n, _, st, cen = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return np.zeros((0, 2), np.float32), 0.0
    w, h, a = st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT], st[1:, cv2.CC_STAT_AREA]
    ok = (a >= 6) & (h >= 3) & (h <= size * 0.15) & (w <= size * 0.15)
    if ok.sum() < 2 * MIN_CELLS * MIN_CELLS // 3:
        return np.zeros((0, 2), np.float32), 0.0
    med = float(np.median(h[ok]))
    ok &= (h >= 0.5 * med) & (h <= 1.6 * med)
    return cen[1:][ok].astype(np.float32), med


def count_by_gaps(values: np.ndarray, gap: float, min_frac: float = 0.3) -> int:
    if len(values) == 0:
        return 0
    v = np.sort(values)
    breaks = np.where(np.diff(v) > gap)[0]
    sizes = np.diff(np.concatenate([[0], breaks + 1, [len(v)]]))
    return int((sizes >= min_frac * np.median(sizes)).sum())


def count_by_profile(binary: np.ndarray, axis: int) -> int:
    proj = (binary > 0).sum(axis=axis).astype(np.float32)
    proj = cv2.GaussianBlur(proj.reshape(-1, 1), (1, 9), 0).ravel()
    if proj.max() - proj.min() < 1e-3:
        return 0
    on = proj > proj.min() + 0.15 * (proj.max() - proj.min())
    edges = np.diff(on.astype(np.int8))
    starts = list(np.where(edges == 1)[0] + 1)
    ends = list(np.where(edges == -1)[0] + 1)
    if on[0]:
        starts.insert(0, 0)
    if on[-1]:
        ends.append(len(on))
    lengths = np.array([e - s for s, e in zip(starts, ends)])
    if len(lengths) == 0:
        return 0
    return int((lengths >= 0.3 * np.median(lengths)).sum())


def _fit_counts(centers: np.ndarray, size: int, rows: int, cols: int
                ) -> Tuple[float, float, np.ndarray, np.ndarray]:
    ch, cw = size / rows, size / cols
    fy, fx = centers[:, 1] / ch, centers[:, 0] / cw
    near = (np.abs(fy - np.floor(fy) - 0.5) < CENTER_TOL) & \
           (np.abs(fx - np.floor(fx) - 0.5) < CENTER_TOL)
    r = np.clip(np.floor(fy), 0, rows - 1).astype(int)
    c = np.clip(np.floor(fx), 0, cols - 1).astype(int)
    occupied = len(set(zip(r[near].tolist(), c[near].tolist())))
    return float(near.mean()), occupied / float(rows * cols), r, c


def lattice_fit(gray: np.ndarray, quad: np.ndarray, size: int = TRIAL_SIZE) -> LatticeFit:
    q = order_corners(quad)
    if abs(cv2.contourArea(q)) < 400:
        return LatticeFit()
    H = cv2.getPerspectiveTransform(q, _unit_square(size))
    warped = cv2.warpPerspective(gray, H, (size, size))
    binary = binarize_rectified(warped)
    centers, med = _letter_components(binary)
    if len(centers) < MIN_CELLS * MIN_CELLS * 0.6:
        return LatticeFit(letters=len(centers))

    rows_options = {count_by_gaps(centers[:, 1], 0.5 * med), count_by_profile(binary, axis=1)}
    cols_options = {count_by_gaps(centers[:, 0], 0.5 * med), count_by_profile(binary, axis=0)}
    best = LatticeFit(letters=len(centers))
    for rows in rows_options:
        for cols in cols_options:
            if not (MIN_CELLS <= rows <= MAX_CELLS and MIN_CELLS <= cols <= MAX_CELLS):
                continue
            fit, occ, _, _ = _fit_counts(centers, size, rows, cols)
            score = fit * occ * (50.0 + 0.5 * rows * cols)
            if score > best.score:
                best = LatticeFit(score, rows, cols, fit, occ, len(centers))
    return best


def refine_quad_by_lattice(gray: np.ndarray, quad: np.ndarray, rows: int, cols: int,
                           iterations: int = 3, size: int = TRIAL_SIZE) -> Optional[np.ndarray]:
    q = order_corners(quad)
    for _ in range(iterations):
        H = cv2.getPerspectiveTransform(q, _unit_square(size))
        binary = binarize_rectified(cv2.warpPerspective(gray, H, (size, size)))
        centers, _ = _letter_components(binary)
        if len(centers) < rows * cols * 0.5:
            return None
        _, _, r, c = _fit_counts(centers, size, rows, cols)
        ideal = np.stack([c + 0.5, r + 0.5], axis=1).astype(np.float32)
        observed = cv2.perspectiveTransform(
            centers.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
        cell_px = np.sqrt(abs(cv2.contourArea(q)) / float(rows * cols))
        G, mask = cv2.findHomography(ideal, observed, cv2.RANSAC, 0.25 * cell_px)
        if G is None or mask is None or mask.sum() < rows * cols * 0.5:
            return None
        outer = np.array([[0, 0], [cols, 0], [cols, rows], [0, rows]], np.float32)
        q = cv2.perspectiveTransform(outer.reshape(-1, 1, 2), G).reshape(4, 2)
        q = order_corners(q)
    return q


def best_candidate(gray: np.ndarray, quads: Sequence[np.ndarray], refine_top: int = 3
                   ) -> Tuple[Optional[np.ndarray], LatticeFit]:
    h, w = gray.shape[:2]
    scored: List[Tuple[LatticeFit, np.ndarray]] = []
    for quad in quads:
        q = np.asarray(quad, np.float32).reshape(4, 2).copy()
        q[:, 0] = np.clip(q[:, 0], 0, w - 1)
        q[:, 1] = np.clip(q[:, 1], 0, h - 1)
        fit = lattice_fit(gray, q)
        if fit.rows:
            scored.append((fit, order_corners(q)))
    if not scored:
        return None, LatticeFit()
    scored.sort(key=lambda t: -t[0].score)

    best, best_q = scored[0]
    for fit, q in scored[:refine_top]:
        if fit.fit >= 0.98 and fit.occupancy >= 0.98:
            continue
        refined = refine_quad_by_lattice(gray, q, fit.rows, fit.cols)
        if refined is None:
            continue
        rfit = lattice_fit(gray, refined)
        if rfit.score > best.score:
            best, best_q = rfit, refined
    if not best.is_grid:
        return None, best
    return best_q, best


__all__ = [
    "LatticeFit",
    "lattice_fit",
    "refine_quad_by_lattice",
    "best_candidate",
    "count_by_gaps",
    "count_by_profile",
]
