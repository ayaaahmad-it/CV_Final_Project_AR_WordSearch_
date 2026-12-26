import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ar_wordsearch.preprocess import apply_median, threshold_adaptive, threshold_otsu
from ar_wordsearch.t1_experiments import (
    Reference,
    add_salt_pepper,
    apply_light,
    evaluate_snapshot,
    grid_accuracy,
    illumination_cases,
    load_truth,
)
from ar_wordsearch.t3.recognize import LetterRecognizer

IMAGE = ROOT / "data" / "example_1.png"
TRUTH = ROOT / "data" / "example_1_grid.txt"
WORDS = [w.strip() for w in (ROOT / "data" / "words.txt").read_text().splitlines() if w.strip()]


@pytest.fixture(scope="module")
def ref():
    return Reference(IMAGE, TRUTH)


def test_truth_file_is_square_grid():
    truth = load_truth(TRUTH)
    assert len(truth) == 10 and all(len(r) == 10 for r in truth)


def test_grid_accuracy_any_orientation():
    truth = ["ABC", "DEF"]
    rotated = np.rot90(np.array([list(r) for r in truth]), 1)
    assert grid_accuracy(rotated.tolist(), truth)[:2] == (6, 6)
    wrong = [["A", "B", "X"], ["D", "E", "F"]]
    assert grid_accuracy(wrong, truth)[:2] == (5, 6)
    assert grid_accuracy([["A"]], truth)[0] == 0


def test_salt_pepper_amount():
    gray = np.full((200, 200), 128, np.uint8)
    noisy = add_salt_pepper(gray, 0.1, np.random.default_rng(1))
    frac = float(np.mean(noisy != 128))
    assert 0.07 < frac < 0.13


def test_illumination_cases_are_uneven():
    cases = illumination_cases((100, 120))
    assert set(cases) == {"uniform", "gradient", "vignette", "hard_shadow"}
    for name, light in cases.items():
        assert light.shape == (100, 120)
        assert 0.0 <= light.min() and light.max() <= 1.0 + 1e-6
        if name != "uniform":
            assert light.max() - light.min() > 0.5


def test_adaptive_beats_otsu_under_gradient(ref):
    lit = apply_median(apply_light(ref.gray, illumination_cases(ref.gray.shape)["gradient"]))
    otsu_acc = ref.read_binary(ref.warp(threshold_otsu(lit), nearest=True))[0]
    adaptive_acc = ref.read_binary(ref.warp(threshold_adaptive(lit), nearest=True))[0]
    assert adaptive_acc >= 0.95
    assert adaptive_acc > otsu_acc


def test_median_removes_salt_pepper_for_reading(ref):
    from ar_wordsearch.t4.lighting import adaptive_binarize
    noisy = add_salt_pepper(ref.gray, 0.05, np.random.default_rng(0))
    raw_acc = ref.read_binary(adaptive_binarize(ref.warp(noisy)))[0]
    med_acc = ref.read_binary(adaptive_binarize(ref.warp(apply_median(noisy))))[0]
    assert med_acc >= 0.95
    assert med_acc > raw_acc


def test_snapshot_evaluation_on_clean_image():
    img = cv2.imread(str(IMAGE))
    row = evaluate_snapshot(img, load_truth(TRUTH), WORDS, LetterRecognizer())
    assert row["detected"] and row["size_ok"]
    assert row["reading_accuracy"] >= 0.95
