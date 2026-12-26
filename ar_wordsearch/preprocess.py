from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np


def apply_gaussian(gray: np.ndarray, ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    return cv2.GaussianBlur(gray, (ksize, ksize), sigma)


def apply_median(gray: np.ndarray, ksize: int = 5) -> np.ndarray:
    return cv2.medianBlur(gray, ksize)


def apply_bilateral(gray: np.ndarray, d: int = 9, sigma_color: float = 75,
                    sigma_space: float = 75) -> np.ndarray:
    return cv2.bilateralFilter(gray, d, sigma_color, sigma_space)


def threshold_otsu(gray: np.ndarray, invert: bool = True) -> np.ndarray:
    flags = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, binary = cv2.threshold(gray, 0, 255, flags + cv2.THRESH_OTSU)
    return binary


def threshold_adaptive(gray: np.ndarray, block_size: int = 31,
                       C: int = 10, invert: bool = True) -> np.ndarray:
    method = cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    type_ = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    return cv2.adaptiveThreshold(gray, 255, method, type_, block_size, C)


def add_gaussian_noise(img: np.ndarray, sigma: float = 15.0) -> np.ndarray:
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    noisy = img.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_motion_blur(img: np.ndarray, size: int = 15, angle: float = 0.0) -> np.ndarray:
    kernel = np.zeros((size, size), dtype=np.float32)
    kernel[size // 2, :] = 1.0 / size
    M = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1.0)
    kernel = cv2.warpAffine(kernel, M, (size, size))
    return cv2.filter2D(img, -1, kernel)


def psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse < 1e-10:
        return 99.0
    return 10.0 * np.log10((255.0 ** 2) / mse)


def preprocess_pipeline(
    frame_bgr: np.ndarray,
    filter_name: str = "median",
    threshold_name: str = "adaptive",
    downscale: float = 0.5,
) -> Dict[str, np.ndarray]:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    if filter_name == "gaussian":
        filtered = apply_gaussian(gray)
    elif filter_name == "bilateral":
        filtered = apply_bilateral(gray)
    else:
        filtered = apply_median(gray)

    if threshold_name == "otsu":
        binary = threshold_otsu(filtered)
    else:
        binary = threshold_adaptive(filtered)

    h, w = binary.shape
    small_w = max(1, int(w * downscale))
    small_h = max(1, int(h * downscale))
    small = cv2.resize(
        binary,
        (small_w, small_h),
        interpolation=cv2.INTER_AREA,
    )

    scale_x = w / float(small_w)
    scale_y = h / float(small_h)

    return {
        "gray": gray,
        "filtered": filtered,
        "binary": binary,
        "downscaled": small,
        "full_shape": (h, w),
        "downscaled_shape": (small_h, small_w),
        "scale_x": scale_x,
        "scale_y": scale_y,
        "downscale_factor": downscale,
    }
