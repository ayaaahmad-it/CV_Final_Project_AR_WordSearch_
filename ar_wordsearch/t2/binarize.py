from __future__ import annotations

import cv2
import numpy as np

LINE_FRACTION = 0.55


def remove_long_lines(binary: np.ndarray, frac: float = LINE_FRACTION) -> np.ndarray:
    h, w = binary.shape[:2]
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, int(w * frac)), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(9, int(h * frac))))
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
    lines = cv2.dilate(cv2.bitwise_or(horizontal, vertical), np.ones((3, 3), np.uint8))
    return cv2.subtract(binary, lines)


def binarize_rectified(rectified: np.ndarray, strip_lines: bool = True) -> np.ndarray:
    gray = rectified if rectified.ndim == 2 else cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if float((binary > 0).mean()) > 0.5:
        binary = cv2.bitwise_not(binary)
    return remove_long_lines(binary) if strip_lines else binary
