from __future__ import annotations

from typing import Any, Dict, Optional

import cv2
import numpy as np

from .binarize import binarize_rectified
from .models import GridResult
from .grid_frame import collect_candidates, detect_grid_frame
from .lattice import best_candidate, lattice_fit
from .corners import map_to_full_resolution, order_corners, refine_subpixel, snap_to_inner_edge
from .perspective import build_homography, warp_image
from .cells import build_cell_map, build_neighbor_map


def _gray_downscaled(t1: Dict[str, Any]) -> np.ndarray:
    gray = t1["gray"]
    sh, sw = t1["downscaled_shape"]
    return cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)


def run_t2(frame_bgr: np.ndarray, t1: Dict[str, Any],
           cell_px: int = 48) -> GridResult:
    binary_small = t1["downscaled"]
    scale_x = float(t1["scale_x"])
    scale_y = float(t1["scale_y"])
    full_h, full_w = t1["full_shape"]
    gray_small = _gray_downscaled(t1)
    gray_full = t1["gray"]

    corners_small, score, rows_small, cols_small = detect_grid_frame(binary_small, gray_small)

    corners_full = None
    if corners_small is not None:
        corners_full = map_to_full_resolution(corners_small, scale_x, scale_y, full_w, full_h)
    else:
        corners_full, fit = best_candidate(gray_full, collect_candidates(t1["binary"], gray_full))
        score, rows_small, cols_small = fit.score, fit.rows, fit.cols

    if corners_full is None:
        debug = frame_bgr.copy()
        cv2.putText(debug, "NO GRID DETECTED", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        return GridResult(
            grid_detected=False,
            debug_image=debug,
            message=f"No Grid Detected (score={score:.1f})",
        )

    fit = lattice_fit(gray_full, corners_full)
    sub = order_corners(refine_subpixel(gray_full, corners_full))
    sub_fit = lattice_fit(gray_full, sub)
    if sub_fit.score >= fit.score:
        corners_full, fit = sub, sub_fit
    inner = snap_to_inner_edge(gray_full, corners_full)
    if inner is not corners_full:
        inner_fit = lattice_fit(gray_full, inner)
        if inner_fit.score >= 0.97 * fit.score:
            corners_full, fit = inner, inner_fit
    score = fit.score
    rows, cols = fit.rows, fit.cols
    if not fit.is_grid:
        rows, cols = rows_small, cols_small

    H, H_inv, warp_w, warp_h = build_homography(corners_full, rows, cols, cell_px=cell_px)
    rectified_bgr = warp_image(frame_bgr, H, warp_w, warp_h)
    rectified_bin = binarize_rectified(rectified_bgr)

    cell_map = build_cell_map(rows, cols, warp_w, warp_h, H_inv)
    neighbor_map = build_neighbor_map(rows, cols)

    debug = frame_bgr.copy()
    pts = corners_full.astype(np.int32)
    for i in range(4):
        cv2.line(debug, tuple(pts[i]), tuple(pts[(i + 1) % 4]), (0, 255, 0), 2)
        cv2.circle(debug, tuple(pts[i]), 7, (0, 0, 255), -1)
        cv2.putText(debug, ["TL", "TR", "BR", "BL"][i],
                    tuple(pts[i] + np.array([8, -8])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
    cv2.putText(debug, f"{rows}x{cols}", (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)

    return GridResult(
        grid_detected=True,
        grid_corners=corners_full,
        rectified_grid=rectified_bgr,
        rectified_binary=rectified_bin,
        rows=rows,
        cols=cols,
        homography_matrix=H,
        inverse_homography_matrix=H_inv,
        cell_map=cell_map,
        neighbor_map=neighbor_map,
        debug_image=debug,
        message=f"grid {rows}x{cols}  score={score:.1f}",
    )


def draw_warped_with_cells(result: GridResult) -> Optional[np.ndarray]:
    if not result.grid_detected or result.rectified_grid is None:
        return None
    img = result.rectified_grid.copy()
    h, w = img.shape[:2]
    for r in range(result.rows + 1):
        y = int(r * h / result.rows)
        cv2.line(img, (0, y), (w, y), (0, 255, 0), 1)
    for c in range(result.cols + 1):
        x = int(c * w / result.cols)
        cv2.line(img, (x, 0), (x, h), (0, 255, 0), 1)
    return img
