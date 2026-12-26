from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


def build_homography(corners_full: np.ndarray, rows: int, cols: int,
                     cell_px: int = 48) -> Tuple[np.ndarray, np.ndarray, int, int]:
    warp_w = max(cols * cell_px, 200)
    warp_h = max(rows * cell_px, 200)
    side = max(warp_w, warp_h)
    dst = np.array([
        [0, 0],
        [warp_w - 1, 0],
        [warp_w - 1, warp_h - 1],
        [0, warp_h - 1],
    ], dtype=np.float32)
    src = corners_full.astype(np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    H_inv = np.linalg.inv(H)
    return H, H_inv, warp_w, warp_h


def warp_image(image: np.ndarray, H: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    return cv2.warpPerspective(image, H, (out_w, out_h), flags=cv2.INTER_LINEAR)


def project_points_to_original(points_warp: np.ndarray, H_inv: np.ndarray) -> np.ndarray:
    pts = points_warp.reshape(-1, 1, 2).astype(np.float32)
    return cv2.perspectiveTransform(pts, H_inv).reshape(-1, 2)
