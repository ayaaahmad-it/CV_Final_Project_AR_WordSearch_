from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np


from .corners import order_corners as _order_corners


def find_quad_contours(binary: np.ndarray, min_area_ratio: float = 0.04,
                       max_area_ratio: float = 0.92, close: bool = True) -> List[np.ndarray]:
    h, w = binary.shape[:2]
    img_area = float(h * w)
    if close:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    quads = []
    for cnt in contours:
        cnt = cv2.convexHull(cnt)
        area = cv2.contourArea(cnt)
        if area < min_area_ratio * img_area or area > max_area_ratio * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        for eps in (0.015, 0.02, 0.03, 0.04):
            approx = cv2.approxPolyDP(cnt, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quads.append(approx.reshape(4, 2).astype(np.float32))
                break
    return quads


def find_black_frame_quads(gray: np.ndarray) -> List[np.ndarray]:
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    thr = int(np.clip(np.percentile(blur, 35), 40, 120))
    _, dark = cv2.threshold(blur, thr, 255, cv2.THRESH_BINARY_INV)
    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, w // 22), 1))
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, h // 22)))
    h_lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kh)
    v_lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kv)
    frame = cv2.bitwise_or(h_lines, v_lines)
    frame = cv2.morphologyEx(frame, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=3)
    return find_quad_contours(frame, min_area_ratio=0.08, max_area_ratio=0.9)


def find_letter_cluster_quads(binary: np.ndarray, gray: Optional[np.ndarray] = None) -> List[np.ndarray]:
    h, w = binary.shape
    scale = max(h, w) / 600.0
    min_a = max(8, int(10 * scale * scale))
    max_a = int(2200 * scale * scale)
    n, lab, st, cents = cv2.connectedComponentsWithStats(binary, connectivity=8)
    centers, areas = [], []
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        bw, bh = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        ar = bw / (bh + 1e-6)
        if min_a < a < max_a and 0.25 < ar < 4.0 and bw < w * 0.15 and bh < h * 0.15:
            centers.append(cents[i])
            areas.append(a)
    if len(centers) < 20:
        return []
    centers = np.array(centers, np.float32)
    areas = np.array(areas)
    centers = centers[areas < np.median(areas) * 2.8]
    if len(centers) < 15:
        return []

    from .density import dense_core_points
    dense, nn = dense_core_points(centers, min_points=15)

    quads = []
    for pts in (dense,):
        if len(pts) < 15:
            continue
        rect = cv2.minAreaRect(pts)
        box = cv2.boxPoints(rect).astype(np.float32)
        for e in (1.02, 1.06, 1.10):
            c = box.mean(axis=0)
            quads.append(c + e * (box - c))

    if gray is not None and len(dense) >= 20:
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.magnitude(grad_x, grad_y)
        s = dense.sum(1)
        d = dense[:, 0] - dense[:, 1]
        letter_corners = np.array([
            dense[np.argmin(s)], dense[np.argmax(d)],
            dense[np.argmax(s)], dense[np.argmin(d)],
        ], np.float32)
        gc = dense.mean(axis=0)
        snapped = []
        for p in letter_corners:
            direction = p - gc
            direction = direction / (np.linalg.norm(direction) + 1e-6)
            best_t, best_val = 0.55 * nn, -1.0
            for t in np.linspace(0.25 * nn, 1.5 * nn, 45):
                q = p + direction * t
                x, y = int(round(q[0])), int(round(q[1]))
                if not (1 <= x < w - 1 and 1 <= y < h - 1):
                    break
                score = float(grad[y, x]) + float(255 - gray[y, x]) * 0.5
                if score > best_val:
                    best_val, best_t = score, t
            snapped.append(p + direction * best_t)
        quads.append(np.array(snapped, dtype=np.float32))

    return quads


def detect_grid_frame(binary_small: np.ndarray, gray_small: Optional[np.ndarray] = None
                      ) -> Tuple[Optional[np.ndarray], float, int, int]:
    from .lattice import best_candidate

    if gray_small is None:
        gray_small = cv2.bitwise_not(binary_small)
    candidates = collect_candidates(binary_small, gray_small)
    if not candidates:
        return None, 0.0, 0, 0

    best_quad, fit = best_candidate(gray_small, candidates)
    if best_quad is None:
        return None, fit.score, 0, 0
    return best_quad, fit.score, fit.rows, fit.cols


def collect_candidates(binary: np.ndarray, gray: np.ndarray) -> List[np.ndarray]:
    candidates: List[np.ndarray] = []
    candidates.extend(find_black_frame_quads(gray))
    candidates.extend(find_quad_contours(binary))
    candidates.extend(find_quad_contours(binary, min_area_ratio=0.01, close=False))
    edges = cv2.Canny(gray, 40, 140)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    candidates.extend(find_quad_contours(edges, min_area_ratio=0.01, close=False))
    candidates.extend(find_letter_cluster_quads(binary, gray))
    return _dedupe(candidates)


def _dedupe(quads: List[np.ndarray], tol: float = 3.0) -> List[np.ndarray]:
    kept: List[np.ndarray] = []
    for q in quads:
        oq = _order_corners(q)
        if all(np.abs(oq - k).max() > tol for k in kept):
            kept.append(oq)
    return kept
