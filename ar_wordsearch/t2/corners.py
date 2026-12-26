from __future__ import annotations

import cv2
import numpy as np


def order_corners(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    ordered = pts[np.argsort(ang)]
    start = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -start, axis=0).astype(np.float32)


def refine_subpixel(gray: np.ndarray, corners: np.ndarray) -> np.ndarray:
    c = corners.reshape(-1, 1, 2).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    try:
        refined = cv2.cornerSubPix(gray, c, winSize=(5, 5), zeroZone=(-1, -1), criteria=criteria)
        return refined.reshape(4, 2)
    except cv2.error:
        return corners.reshape(4, 2)


def map_to_full_resolution(corners_small: np.ndarray, scale_x: float, scale_y: float,
                           full_w: int, full_h: int) -> np.ndarray:
    corners = corners_small.copy().astype(np.float32)
    corners[:, 0] *= scale_x
    corners[:, 1] *= scale_y
    corners[:, 0] = np.clip(corners[:, 0], 0, full_w - 1)
    corners[:, 1] = np.clip(corners[:, 1], 0, full_h - 1)
    return order_corners(corners)


def snap_to_inner_edge(gray: np.ndarray, corners: np.ndarray, size: int = 600,
                       max_frac: float = 0.06) -> np.ndarray:
    corners = np.asarray(corners, np.float32).reshape(4, 2)
    dst = np.float32([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]])
    Hq = cv2.getPerspectiveTransform(corners, dst)
    warped = cv2.warpPerspective(gray, Hq, (size, size), flags=cv2.INTER_LINEAR)
    thr, _ = cv2.threshold(warped, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = (warped < thr).astype(np.float32)
    span = slice(int(0.1 * size), int(0.9 * size))
    limit = int(max_frac * size)

    def run(profile: np.ndarray) -> float:
        k = 0
        while k < 3 and k < limit and profile[k] < 0.6:
            k += 1
        start = k
        while k < limit and profile[k] >= 0.6:
            k += 1
        if k == start or k >= limit:
            return 0.0
        frac = profile[k] / 0.6 if k < len(profile) else 0.0
        return float(k + min(frac, 1.0) * 0.5)

    top = run(dark[:, span].mean(axis=1))
    bottom = run(dark[::-1, span].mean(axis=1))
    left = run(dark[span, :].mean(axis=0))
    right = run(dark[span, ::-1].mean(axis=0))
    if top == bottom == left == right == 0.0:
        return corners
    inner = np.float32([[left, top], [size - 1 - right, top],
                        [size - 1 - right, size - 1 - bottom], [left, size - 1 - bottom]])
    back = cv2.perspectiveTransform(inner.reshape(-1, 1, 2), np.linalg.inv(Hq))
    return back.reshape(4, 2).astype(np.float32)
