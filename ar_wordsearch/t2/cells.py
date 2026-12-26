from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .models import Cell
from .perspective import project_points_to_original


def build_cell_map(rows: int, cols: int, warp_w: int, warp_h: int,
                   H_inv: np.ndarray) -> List[Cell]:
    cell_w = warp_w / cols
    cell_h = warp_h / rows
    centers_warp = []
    meta = []
    for r in range(rows):
        for c in range(cols):
            cx = (c + 0.5) * cell_w
            cy = (r + 0.5) * cell_h
            centers_warp.append([cx, cy])
            x1, y1 = int(c * cell_w), int(r * cell_h)
            x2, y2 = int((c + 1) * cell_w), int((r + 1) * cell_h)
            meta.append((r, c, cx, cy, x1, y1, x2, y2))

    pts_orig = project_points_to_original(np.array(centers_warp, dtype=np.float32), H_inv)

    cells = []
    for i, (r, c, cx, cy, x1, y1, x2, y2) in enumerate(meta):
        cells.append(Cell(
            row=r, col=c,
            bbox_warp=(x1, y1, x2, y2),
            center_warp=(cx, cy),
            center_orig=(float(pts_orig[i, 0]), float(pts_orig[i, 1])),
        ))
    return cells


def build_neighbor_map(rows: int, cols: int) -> Dict[Tuple[int, int], List[Tuple[int, int]]]:
    neighbors = {}
    for r in range(rows):
        for c in range(cols):
            nbs = []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < rows and 0 <= cc < cols:
                        nbs.append((rr, cc))
            neighbors[(r, c)] = nbs
    return neighbors
