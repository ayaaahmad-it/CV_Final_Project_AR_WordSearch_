from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def infer_rows_cols(warped_bin: np.ndarray, lo: int = 6, hi: int = 18,
                    hint: Tuple[int, int] = (0, 0)) -> Tuple[int, int]:
    h, w = warped_bin.shape

    def peaks_from_profile(proj: np.ndarray, length: int) -> int:
        s = cv2.GaussianBlur(proj.astype(np.float32).reshape(-1, 1), (1, 21), 0).ravel()
        if s.max() - s.min() < 1e-3:
            return lo
        thr = 0.2 * (s.max() - s.min()) + s.min()
        mask = (s > thr).astype(np.uint8)
        runs, in_run, start = [], False, 0
        for i, v in enumerate(mask):
            if v and not in_run:
                in_run, start = True, i
            elif not v and in_run:
                in_run = False
                runs.append((start, i))
        if in_run:
            runs.append((start, len(mask)))
        min_len = max(3, length // 45)
        return max(len([r for r in runs if r[1] - r[0] >= min_len]), 1)

    rows_p = peaks_from_profile(np.sum(warped_bin > 0, axis=1), h)
    cols_p = peaks_from_profile(np.sum(warped_bin > 0, axis=0), w)

    scale = h / 500.0
    min_a = max(8, int(12 * scale * scale))
    max_a = int(1600 * scale * scale)
    n, _, st, cents = cv2.connectedComponentsWithStats(warped_bin, connectivity=8)
    centers = []
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        bw, bh = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        if min_a < a < max_a and bw < w * 0.2 and bh < h * 0.2:
            centers.append(cents[i])

    rows_c = cols_c = 0
    if len(centers) >= 30:
        pts = np.array(centers)
        ys, xs = np.sort(pts[:, 1]), np.sort(pts[:, 0])
        tol = h / 13.0

        def clusters(vals, tol):
            c, last = 1, vals[0]
            for v in vals[1:]:
                if v - last > tol:
                    c += 1
                last = v
            return c

        rows_c, cols_c = clusters(ys, tol * 0.55), clusters(xs, tol * 0.55)

    def pick(lattice, profile, hint_v):
        if lo <= lattice <= hi:
            return lattice
        if lo <= profile <= hi:
            return profile
        if lo <= hint_v <= hi:
            return hint_v
        return int(np.clip(max(lattice, profile, lo), lo, hi))

    rows = pick(rows_c, rows_p, hint[0])
    cols = pick(cols_c, cols_p, hint[1])

    n_let = len(centers)
    if n_let >= 50:
        side = int(round(n_let ** 0.5))
        if lo <= side <= hi and abs(side * side - n_let) <= n_let * 0.25:
            if abs(rows - cols) > 2 or abs(rows * cols - n_let) > abs(side * side - n_let):
                rows = cols = side

    return int(rows), int(cols)
