from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import cv2
import numpy as np


class ARProjector:

    def __init__(self, H_inv: np.ndarray, warp_w: int, warp_h: int,
                 rows: int, cols: int):
        self.H_inv = np.asarray(H_inv, np.float32)
        self.warp_w = int(warp_w)
        self.warp_h = int(warp_h)
        self.rows = int(rows)
        self.cols = int(cols)
        self.cell_w = self.warp_w / max(self.cols, 1)
        self.cell_h = self.warp_h / max(self.rows, 1)

    def project_points(self, points_warp: np.ndarray) -> np.ndarray:
        pts = np.asarray(points_warp, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H_inv).reshape(-1, 2)

    def cell_quad_warp(self, row: int, col: int) -> np.ndarray:
        x1, y1 = col * self.cell_w, row * self.cell_h
        x2, y2 = (col + 1) * self.cell_w, (row + 1) * self.cell_h
        return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)

    def cell_quad_orig(self, row: int, col: int) -> np.ndarray:
        return self.project_points(self.cell_quad_warp(row, col))

    def cell_center_orig(self, row: int, col: int) -> np.ndarray:
        cx = (col + 0.5) * self.cell_w
        cy = (row + 0.5) * self.cell_h
        return self.project_points([[cx, cy]])[0]

    def word_center_orig(self, cells: Sequence[Tuple[int, int]]) -> np.ndarray:
        pts = np.array([self.cell_center_orig(r, c) for r, c in cells], np.float32)
        return pts.mean(axis=0)
