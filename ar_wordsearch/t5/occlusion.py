"""Cell-level occlusion detection (T5): which grid cells a hand or pen covers.

Each cell of the rectified grid is compared with a reference taken right after
the letters were read, using three classical cues that ignore shading, blur
and small misalignment:

* saturation increase  - skin is coloured, paper and ink are grey;
* contrast drop        - the letter's ink contrast (std / mean, so shading
                         cancels) disappears under a smooth hand;
* low-resolution NCC   - the coarse 4x4 shape of the letter no longer matches.

A cell is covered when its saturation rises clearly, or when both its
contrast and shape are gone. Neighbours of covered cells are added on weaker
evidence so the line stops at the hand edge. A cell is released only after
being clear for a few frames, so the lines do not flicker at the edge.
The mask is kept unchanged on blurred frames, where these cues are unreliable.
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

_LOW = 4  # side of the low-resolution letter shape per cell


class OcclusionMask:
    def __init__(self, px_per_cell: int = 16, sat_delta: float = 0.12,
                 contrast_ratio: float = 0.35, shape_ncc: float = 0.5,
                 release_frames: int = 2, adapt: float = 0.05):
        self.n = int(px_per_cell)
        self.sat_delta = float(sat_delta)
        self.contrast_ratio = float(contrast_ratio)
        self.shape_ncc = float(shape_ncc)
        self.release_frames = max(1, int(release_frames))
        self.adapt = float(adapt)
        self.rows = self.cols = 0
        self.reference: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self.cells: Optional[np.ndarray] = None
        self.mask: Optional[np.ndarray] = None
        self._clear_run: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.reference = None
        self.cells = None
        self.mask = None
        self._clear_run = None

    @property
    def covered_share(self) -> float:
        return float(self.cells.mean()) if self.cells is not None else 0.0

    def _warp(self, frame: np.ndarray, tracker) -> Optional[np.ndarray]:
        rect = tracker.warp_grid(frame, self.cols * self.n, self.rows * self.n)
        if rect is None:
            return None
        if rect.ndim == 2:
            rect = cv2.cvtColor(rect, cv2.COLOR_GRAY2BGR)
        return rect.astype(np.float32)

    def _cell_stats(self, rect: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        R, C, n = self.rows, self.cols, self.n
        gray = rect.mean(axis=2)
        hi, lo = rect.max(axis=2), rect.min(axis=2)
        sat = (hi - lo) / np.maximum(hi, 1.0)

        def per_cell(img):
            return img.reshape(R, n, C, n).transpose(0, 2, 1, 3).reshape(R, C, -1)

        g = per_cell(gray)
        mean = g.mean(axis=2)
        contrast = g.std(axis=2) / np.maximum(mean, 1.0)
        saturation = per_cell(sat).mean(axis=2)
        small = cv2.resize(cv2.GaussianBlur(gray, (0, 0), n / 8.0), (C * _LOW, R * _LOW),
                           interpolation=cv2.INTER_AREA)
        shape = small.reshape(R, _LOW, C, _LOW).transpose(0, 2, 1, 3).reshape(R, C, -1)
        shape = shape - shape.mean(axis=2, keepdims=True)
        return contrast, saturation, shape

    def set_reference(self, frame: np.ndarray, tracker, rows: int, cols: int) -> None:
        self.rows, self.cols = int(rows), int(cols)
        rect = self._warp(frame, tracker)
        self.reference = None if rect is None else self._cell_stats(rect)
        self.cells = np.zeros((self.rows, self.cols), bool)
        self._clear_run = np.full((self.rows, self.cols), self.release_frames, np.int32)
        self.mask = None

    def detect(self, rect: np.ndarray) -> np.ndarray:
        """Raw per-cell decision for one rectified frame (no temporal smoothing)."""
        ref_con, ref_sat, ref_shape = self.reference
        con, sat, shape = self._cell_stats(rect)
        d_sat = sat - ref_sat
        con_ratio = con / np.maximum(ref_con, 1e-3)
        num = (shape * ref_shape).sum(axis=2)
        den = np.sqrt((shape * shape).sum(axis=2) * (ref_shape * ref_shape).sum(axis=2)) + 1e-3
        ncc = num / den
        strong = (d_sat > self.sat_delta) | ((con_ratio < self.contrast_ratio)
                                             & (ncc < self.shape_ncc))
        weak = (d_sat > 0.5 * self.sat_delta) | ((con_ratio < 0.6) & (ncc < 0.7))
        near = cv2.dilate(strong.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        covered = strong | (weak & near)
        if self.adapt > 0:
            keep = ~near
            a = self.adapt
            ref_con[keep] = (1 - a) * ref_con[keep] + a * con[keep]
            ref_sat[keep] = (1 - a) * ref_sat[keep] + a * sat[keep]
            ref_shape[keep] = (1 - a) * ref_shape[keep] + a * shape[keep]
        return covered

    def compute(self, frame: np.ndarray, tracker, skip: bool = False) -> Optional[np.ndarray]:
        if self.reference is None:
            return None
        if not skip:
            rect = self._warp(frame, tracker)
            if rect is None:
                return self.mask
            covered = self.detect(rect)
            self._clear_run = np.where(covered, 0, self._clear_run + 1)
            self.cells = covered | (self._clear_run < self.release_frames)
        elif self.cells is None:
            return None
        n = self.n
        self.mask = np.repeat(np.repeat(self.cells.astype(np.float32), n, axis=0), n, axis=1)
        return self.mask

    def state(self) -> dict:
        """Snapshot used to restore the mask when the same page is found again."""
        if self.reference is None:
            return {}
        return {"rows": self.rows, "cols": self.cols,
                "reference": tuple(x.copy() for x in self.reference)}

    def restore(self, state: dict) -> None:
        if not state:
            return
        self.rows, self.cols = state["rows"], state["cols"]
        self.reference = tuple(x.copy() for x in state["reference"])
        self.cells = np.zeros((self.rows, self.cols), bool)
        self._clear_run = np.full((self.rows, self.cols), self.release_frames, np.int32)
        self.mask = None


__all__ = ["OcclusionMask"]
