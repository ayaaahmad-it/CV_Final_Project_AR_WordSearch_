from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Cell:
    row: int
    col: int
    bbox_warp: Tuple[int, int, int, int]
    center_warp: Tuple[float, float]
    center_orig: Tuple[float, float]


@dataclass
class GridResult:
    grid_detected: bool
    grid_corners: Optional[np.ndarray] = None
    rectified_grid: Optional[np.ndarray] = None
    rectified_binary: Optional[np.ndarray] = None
    rows: int = 0
    cols: int = 0
    homography_matrix: Optional[np.ndarray] = None
    inverse_homography_matrix: Optional[np.ndarray] = None
    cell_map: List[Cell] = field(default_factory=list)
    neighbor_map: Dict[Tuple[int, int], List[Tuple[int, int]]] = field(default_factory=dict)
    debug_image: Optional[np.ndarray] = None
    message: str = ""

    @property
    def found(self) -> bool:
        return self.grid_detected

    @property
    def corners(self):
        return self.grid_corners

    @property
    def H(self):
        return self.homography_matrix

    @property
    def H_inv(self):
        return self.inverse_homography_matrix

    @property
    def warped_bgr(self):
        return self.rectified_grid

    @property
    def warped(self):
        return self.rectified_binary

    @property
    def cells(self):
        return self.cell_map

    @property
    def neighbors(self):
        return self.neighbor_map
