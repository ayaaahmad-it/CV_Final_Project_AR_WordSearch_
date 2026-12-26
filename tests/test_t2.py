import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ar_wordsearch.preprocess import preprocess_pipeline
from ar_wordsearch.t2.detector import run_t2
from ar_wordsearch.t2.corners import order_corners
from ar_wordsearch.t2.cells import build_neighbor_map
from ar_wordsearch.t2.dimensions import infer_rows_cols

DATA = ROOT / "data" / "example_1.png"


@pytest.fixture
def sample_frame():
    img = cv2.imread(str(DATA))
    assert img is not None
    return img


def test_order_corners_rotation_invariant():
    pts = np.array([[10, 10], [100, 10], [100, 80], [10, 80]], dtype=np.float32)
    shuffled = pts[[2, 0, 3, 1]]
    ordered = order_corners(shuffled)
    assert ordered.shape == (4, 2)
    assert ordered[0].sum() <= ordered[1].sum()
    assert ordered[0].sum() <= ordered[3].sum()


def test_neighbor_map_bounds():
    nmap = build_neighbor_map(3, 3)
    assert len(nmap[(0, 0)]) == 3
    assert len(nmap[(1, 1)]) == 8
    assert (0, 0) not in nmap[(0, 0)]


def test_t2_on_example(sample_frame):
    t1 = preprocess_pipeline(sample_frame, downscale=0.5)
    assert "scale_x" in t1 and "downscaled" in t1
    result = run_t2(sample_frame, t1)
    assert result.grid_detected is True
    assert result.rows >= 6 and result.cols >= 6
    assert result.grid_corners is not None and result.grid_corners.shape == (4, 2)
    assert result.homography_matrix is not None
    assert result.inverse_homography_matrix is not None
    assert result.rectified_grid is not None
    assert len(result.cell_map) == result.rows * result.cols
    assert len(result.neighbor_map) == result.rows * result.cols


def test_t2_rejection_blank():
    blank = np.full((400, 400, 3), 200, dtype=np.uint8)
    t1 = preprocess_pipeline(blank, downscale=0.5)
    result = run_t2(blank, t1)
    assert result.grid_detected is False
    assert "No Grid" in result.message or result.grid_detected is False


def test_infer_rows_cols_synthetic():
    img = np.zeros((320, 320), dtype=np.uint8)
    for r in range(8):
        for c in range(8):
            cy, cx = 20 + r * 40, 20 + c * 40
            cv2.rectangle(img, (cx - 8, cy - 8), (cx + 8, cy + 8), 255, -1)
    rows, cols = infer_rows_cols(img)
    assert 6 <= rows <= 12
    assert 6 <= cols <= 12


from ar_wordsearch.t2.lattice import lattice_fit, refine_quad_by_lattice


def _detect(img):
    return run_t2(img, preprocess_pipeline(img))


def _is_convex_clockwise(q):
    turns = []
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        turns.append((b - a)[0] * (c - b)[1] - (b - a)[1] * (c - b)[0])
    return all(t > 0 for t in turns)


@pytest.mark.parametrize("angle", range(0, 360, 15))
def test_order_corners_never_crossed(angle):
    square = np.array([[-50, -50], [50, -50], [50, 50], [-50, 50]], np.float32)
    t = np.deg2rad(angle)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]], np.float32)
    pts = square @ R.T + 200
    ordered = order_corners(pts[[3, 1, 0, 2]])
    assert _is_convex_clockwise(ordered)
    assert np.argmin(ordered.sum(axis=1)) == 0


@pytest.mark.parametrize("angle", [0, 30, 45, 90, 135, 180, 225, 300])
def test_detection_any_rotation(sample_frame, angle):
    img = cv2.copyMakeBorder(sample_frame, 300, 300, 300, 300,
                             cv2.BORDER_CONSTANT, value=(180, 170, 160))
    M = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), angle, 1.0)
    img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderValue=(180, 170, 160))
    img = cv2.resize(img, (1280, int(1280 * img.shape[0] / img.shape[1])))
    res = _detect(img)
    assert res.grid_detected and (res.rows, res.cols) == (10, 10)
    assert _is_convex_clockwise(res.grid_corners)


def test_grid_chosen_over_larger_paper():
    img = cv2.imread(str(ROOT / "data" / "example_2.jpg"))
    res = _detect(img)
    assert res.grid_detected and (res.rows, res.cols) == (12, 12)
    grid_area = cv2.contourArea(res.grid_corners)
    assert grid_area < 0.3 * img.shape[0] * img.shape[1]


def test_strong_perspective_photo():
    img = cv2.imread(str(ROOT / "data" / "user_angle.jpg"))
    res = _detect(img)
    assert res.grid_detected and (res.rows, res.cols) == (10, 10)


def test_square_cells_and_inverse_homography(sample_frame):
    res = _detect(sample_frame)
    h, w = res.rectified_grid.shape[:2]
    assert w / res.cols == pytest.approx(h / res.rows)
    assert np.allclose(res.homography_matrix @ res.inverse_homography_matrix,
                       np.eye(3), atol=1e-6)
    rect = cv2.perspectiveTransform(res.grid_corners.reshape(-1, 1, 2),
                                    res.homography_matrix).reshape(4, 2)
    assert np.allclose(rect, [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], atol=1.0)


def test_cell_centres_in_image(sample_frame):
    res = _detect(sample_frame)
    cell = next(c for c in res.cell_map if (c.row, c.col) == (5, 6))
    expect = cv2.perspectiveTransform(np.float32([[cell.center_warp]]),
                                      res.inverse_homography_matrix)[0, 0]
    assert np.allclose(cell.center_orig, expect, atol=1e-3)
    assert cv2.pointPolygonTest(res.grid_corners.reshape(-1, 1, 2),
                                tuple(map(float, cell.center_orig)), False) > 0
    assert len(res.neighbor_map[(5, 6)]) == 8


def _text_page(capitals):
    rng = np.random.default_rng(0)
    words = "the quick brown fox jumps over the lazy dog while vision students read".split()
    page = np.full((720, 1280, 3), 235, np.uint8)
    for y in range(60, 700, 36):
        line = " ".join(rng.choice(words, 8))
        line = line.upper() if capitals else line.capitalize()
        cv2.putText(page, line, (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
    return page


@pytest.mark.parametrize("name", ["text_page", "capitals_text_page", "noise", "empty_frame"])
def test_rejection(name):
    rng = np.random.default_rng(1)
    frames = {
        "text_page": _text_page(False),
        "capitals_text_page": _text_page(True),
        "noise": rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8),
        "empty_frame": cv2.rectangle(np.full((720, 1280, 3), 235, np.uint8),
                                     (300, 100), (900, 650), (0, 0, 0), 8),
    }
    res = _detect(frames[name])
    assert res.grid_detected is False
    assert "No Grid" in res.message


def test_lattice_refinement_fixes_bad_corners(sample_frame):
    gray = cv2.cvtColor(sample_frame, cv2.COLOR_BGR2GRAY)
    good = _detect(sample_frame).grid_corners
    bad = good + np.float32([[45, -20], [-50, 35], [-40, -45], [35, 40]])
    assert lattice_fit(gray, bad).fit < 0.9
    fixed = refine_quad_by_lattice(gray, bad, 10, 10)
    assert fixed is not None
    assert lattice_fit(gray, fixed).fit > 0.95
