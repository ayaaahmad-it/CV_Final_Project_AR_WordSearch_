from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def to_gray(frame_bgr: np.ndarray) -> np.ndarray:
    if frame_bgr is None:
        raise ValueError("frame is None")
    if frame_bgr.ndim == 3:
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return frame_bgr


def normalize_background(gray: np.ndarray, sigma: float = 25.0) -> np.ndarray:
    h, w = gray.shape[:2]
    ds = 4
    small = cv2.resize(gray, (max(1, w // ds), max(1, h // ds)),
                       interpolation=cv2.INTER_AREA)
    bg_small = cv2.GaussianBlur(small.astype(np.float32), (0, 0), sigma / ds)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    bg = np.maximum(bg, 1.0)
    flat = gray.astype(np.float32) / bg
    flat = flat / max(float(flat.mean()), 1e-6) * 128.0
    return np.clip(flat, 0, 255).astype(np.uint8)


def apply_clahe(gray: np.ndarray, clip_limit: float = 2.5,
                tile: int = 8) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    return clahe.apply(gray)


def normalize_lighting(frame_bgr: np.ndarray, clip_limit: float = 2.5) -> np.ndarray:
    gray = to_gray(frame_bgr)
    return apply_clahe(normalize_background(gray), clip_limit=clip_limit)


def adaptive_binarize(gray: np.ndarray, block_size: int = 31,
                      c: int = 7) -> np.ndarray:
    block_size = block_size if block_size % 2 == 1 else block_size + 1
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
        block_size, c,
    )


def ink_is_bright(gray: np.ndarray) -> bool:
    g = gray.astype(np.float32)
    sigma = max(3.0, min(g.shape[:2]) / 40.0)
    d = g - cv2.GaussianBlur(g, (0, 0), sigma)
    lo, hi = np.percentile(d, [1, 99])
    return float(hi) > float(-lo)


def read_binarize(frame_bgr: np.ndarray,
                  block_size: int = 31, c: int = 7) -> np.ndarray:
    gray = to_gray(frame_bgr)
    if ink_is_bright(gray):
        gray = cv2.bitwise_not(gray)
    return adaptive_binarize(normalize_lighting(gray), block_size, c)


def unsharp(gray: np.ndarray, amount: float = 1.0) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (0, 0), 1.5)
    return np.clip(gray.astype(np.float32) + amount * (gray - blur), 0, 255).astype(np.uint8)


def light_stats(gray: np.ndarray) -> dict:
    if gray is None:
        return {"mean": 0.0, "std": 0.0}
    return {"mean": float(gray.mean()), "std": float(gray.std())}


__all__ = [
    "to_gray",
    "normalize_background",
    "apply_clahe",
    "normalize_lighting",
    "adaptive_binarize",
    "read_binarize",
    "ink_is_bright",
    "unsharp",
    "light_stats",
]
