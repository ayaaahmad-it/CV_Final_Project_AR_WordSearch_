import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ar_wordsearch.video_source import VideoSource
from ar_wordsearch.preprocess import (
    apply_gaussian,
    apply_median,
    apply_bilateral,
    threshold_otsu,
    threshold_adaptive,
    add_gaussian_noise,
    add_motion_blur,
    psnr,
    preprocess_pipeline,
)


DATA = ROOT / "data" / "example_1.png"


@pytest.fixture
def sample_gray():
    img = cv2.imread(str(DATA))
    assert img is not None
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def test_video_source_images():
    vs = VideoSource(str(ROOT / "data"), loop_images=False)
    assert vs.mode == "images"
    ok, frame = vs.read()
    assert ok and frame is not None
    vs.release()


def test_filters_preserve_shape(sample_gray):
    for fn in (apply_gaussian, apply_median, apply_bilateral):
        out = fn(sample_gray)
        assert out.shape == sample_gray.shape
        assert out.dtype == np.uint8


def test_thresholds_binary(sample_gray):
    for fn in (threshold_otsu, threshold_adaptive):
        out = fn(sample_gray)
        assert set(np.unique(out)).issubset({0, 255})


def test_psnr_identical(sample_gray):
    assert psnr(sample_gray, sample_gray) > 50


def test_noise_and_blur(sample_gray):
    noisy = add_gaussian_noise(sample_gray, sigma=10)
    blurred = add_motion_blur(sample_gray, size=9)
    assert noisy.shape == sample_gray.shape
    assert blurred.shape == sample_gray.shape
    assert psnr(sample_gray, noisy) < 40


def test_pipeline(sample_gray):
    bgr = cv2.cvtColor(sample_gray, cv2.COLOR_GRAY2BGR)
    res = preprocess_pipeline(bgr)
    assert "gray" in res and "binary" in res and "downscaled" in res
    assert res["downscaled"].shape[0] < res["binary"].shape[0]
