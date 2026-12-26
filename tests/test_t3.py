import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ar_wordsearch.t3.glyphs import normalize_glyph
from ar_wordsearch.t3.recognize import LetterRecognizer, solve_grid
from ar_wordsearch.t3.search import find_words


def build_rectified(letters, cell: int = 48, scale: float = 1.2, thickness: int = 2):
    rows, cols = len(letters), len(letters[0])
    img = np.zeros((rows * cell, cols * cell), np.uint8)
    for r in range(rows):
        for c in range(cols):
            ch = letters[r][c]
            (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            x = c * cell + (cell - tw) // 2
            y = r * cell + (cell + th) // 2
            cv2.putText(img, ch, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thickness, cv2.LINE_AA)
    return img


def make_letters(rows=7, cols=7, seed=3):
    import random
    random.seed(seed)
    grid = [[random.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(cols)] for _ in range(rows)]
    return grid


def test_normalize_glyph_empty():
    assert normalize_glyph(np.zeros((40, 40), np.uint8)) is None


def test_find_words_pure_grid_directions():
    grid = [
        list("XCATX"),
        list("XRAMX"),
        list("XXOXX"),
        list("XXXDX"),
        list("XXXXX"),
    ]
    matches = find_words(grid, ["CAT", "RAM", "ROD", "DOG"])
    names = {m.word for m in matches}
    assert "CAT" in names
    assert "RAM" in names
    assert "ROD" in names
    assert "DOG" not in names
    cat = next(m for m in matches if m.word == "CAT")
    assert cat.cells == [(0, 1), (0, 2), (0, 3)]
    rod = next(m for m in matches if m.word == "ROD")
    assert rod.cells == [(1, 1), (2, 2), (3, 3)]


def test_find_words_vertical():
    grid = [
        list("XGX"),
        list("XOX"),
        list("XDX"),
    ]
    matches = find_words(grid, ["GOD"])
    assert matches and matches[0].cells == [(0, 1), (1, 1), (2, 1)]


def test_solve_grid_recognizes_planted_words():
    letters = make_letters()
    for k, ch in enumerate("CAMERA"):
        letters[1][k] = ch
    for k, ch in enumerate("VISION"):
        letters[k][6] = ch

    rectified = build_rectified(letters)
    res = solve_grid(rectified, len(letters), len(letters[0]),
                     ["CAMERA", "VISION", "ROBOT"])

    found = {m.word for m in res.word_matches}
    assert "CAMERA" in found, f"words found: {found}"
    assert "ROBOT" not in found

    correct = sum(res.letters[r][c] == letters[r][c]
                  for r in range(len(letters)) for c in range(len(letters[0])))
    assert correct >= 0.85 * len(letters) * len(letters[0]), f"accuracy {correct}/{len(letters)*len(letters[0])}"


def test_recognition_confidence_positive():
    letters = make_letters(rows=5, cols=5, seed=7)
    rectified = build_rectified(letters)
    res = solve_grid(rectified, 5, 5, [])
    assert res.confidence.shape == (5, 5)
    assert float(res.confidence.mean()) > 0.4


def _ref_glyph(ch, font=cv2.FONT_HERSHEY_SIMPLEX, thickness=3, scale=3.2):
    from ar_wordsearch.t3.glyphs import normalize_glyph
    canvas = np.zeros((140, 140), np.uint8)
    cv2.putText(canvas, ch, (15, 110), font, scale, 255, thickness, cv2.LINE_AA)
    return normalize_glyph(canvas, inset=0.0)


def test_top3_candidates_per_cell():
    letters = make_letters(rows=4, cols=4, seed=11)
    rectified = build_rectified(letters)
    res = solve_grid(rectified, 4, 4, [])
    assert len(res.candidates) == 4 and len(res.candidates[0]) == 4
    for r in range(4):
        for c in range(4):
            top = res.candidates[r][c]
            assert len(top) == 3, f"cell {r},{c} has {len(top)} candidates"
            scores = [s for _, s in top]
            assert scores == sorted(scores, reverse=True)
            assert top[0][0] == res.letters[r][c]


def test_holes_and_aspect_features():
    from ar_wordsearch.t3.features import aspect_ratio, count_holes
    assert count_holes(_ref_glyph("O")) == 1
    assert count_holes(_ref_glyph("D")) == 1
    assert count_holes(_ref_glyph("I")) == 0
    assert aspect_ratio(_ref_glyph("I")) < aspect_ratio(_ref_glyph("O"))


def test_features_resolve_confusable_pairs():
    from ar_wordsearch.t3.features import refine_candidates
    rec = LetterRecognizer()
    o = refine_candidates(_ref_glyph("O"), [("Q", 0.80), ("O", 0.78), ("D", 0.70)], rec.prototypes)
    assert o[0][0] == "O", o
    d = refine_candidates(_ref_glyph("D"), [("O", 0.80), ("D", 0.78), ("Q", 0.70)], rec.prototypes)
    assert d[0][0] == "D", d
    q = refine_candidates(_ref_glyph("Q"), [("O", 0.80), ("Q", 0.78)], rec.prototypes)
    assert q[0][0] == "Q", q
    i = refine_candidates(_ref_glyph("I"), [("L", 0.72), ("I", 0.70)], rec.prototypes)
    assert i[0][0] == "I", i
    b = refine_candidates(_ref_glyph("B"), [("S", 0.70), ("B", 0.66)], rec.prototypes)
    assert b[0][0] == "B", b
    far = refine_candidates(_ref_glyph("O"), [("Q", 0.95), ("O", 0.60)], rec.prototypes)
    assert far[0][0] == "Q"


def test_orientation_search_reads_upside_down_grid():
    letters = [list("XXXXXXX") for _ in range(7)]
    for k, ch in enumerate("CAMERA"):
        letters[1][k] = ch
    rectified = build_rectified(letters)
    upside_down = cv2.rotate(rectified, cv2.ROTATE_180)

    res = solve_grid(upside_down, 7, 7, ["CAMERA"])
    assert res.rotation == 180, f"orientation {res.rotation}"
    assert "CAMERA" in res.words()
    match = next(m for m in res.word_matches if m.word == "CAMERA")
    assert set(match.cells) == {(5, k) for k in range(1, 7)}


def _cat_grid(q_score):
    grid = [list("CQT"), list("XXX"), list("XXX")]
    cands = [
        [[("C", 0.9), ("G", 0.2), ("O", 0.1)],
         [("Q", q_score), ("A", q_score - 0.05), ("O", 0.2)],
         [("T", 0.9), ("I", 0.1), ("F", 0.1)]],
        [[("X", 0.9)], [("X", 0.9)], [("X", 0.9)]],
        [[("X", 0.9)], [("X", 0.9)], [("X", 0.9)]],
    ]
    return grid, cands


def test_tolerant_search_uses_candidates():
    grid, cands = _cat_grid(0.55)
    exact = find_words(grid, ["CAT"], candidates=cands, max_substitutions=0)
    assert exact == []
    tolerant = find_words(grid, ["CAT"], candidates=cands, max_substitutions=1)
    assert tolerant, "tolerant search found nothing"
    assert tolerant[0].approximate and tolerant[0].mismatches == 1
    assert tolerant[0].status == "found with doubt"
    assert tolerant[0].cells == [(0, 0), (0, 1), (0, 2)]
    assert tolerant[0].substituted == [(0, 1)]


def test_tolerant_search_never_changes_a_confident_cell():
    grid, cands = _cat_grid(0.9)
    assert find_words(grid, ["CAT"], candidates=cands, max_substitutions=2) == []


def test_search_report_found_not_found_direction():
    from ar_wordsearch.t3.search import search_words
    grid = [list("CAMERAX"), list("XXXXXXX"), list("XEXXXXX"), list("XDXXXXX"),
            list("XGXXXXX"), list("XEXXXXX"), list("XXXXXXX")]
    res = {r.word: r for r in search_words(grid, ["camera", "EGDE", "ROBOT", "CAMERA"])}
    assert list(res) == ["CAMERA", "EGDE", "ROBOT"]
    assert res["CAMERA"].status == "found"
    assert res["CAMERA"].start == (0, 0) and res["CAMERA"].direction == "right"
    assert res["CAMERA"].cells == [(0, k) for k in range(6)]
    assert res["EGDE"].direction == "up" and res["EGDE"].start == (5, 1)
    assert res["ROBOT"].status == "not found" and res["ROBOT"].cells == []
    d = res["ROBOT"].to_dict()
    assert d["found"] is False and d["start"] is None


def test_search_repeated_crossing_and_palindrome():
    from ar_wordsearch.t3.search import search_words
    grid = [list("RADAR"),
            list("XXXXX"),
            list("DOGXX"),
            list("OXXXX"),
            list("GXXXX")]
    res = {r.word: r for r in search_words(grid, ["RADAR", "DOG"])}
    assert len(res["RADAR"].matches) == 1
    cells = [set(m.cells) for m in res["DOG"].matches]
    assert len(cells) == 2 and cells[0] & cells[1] == {(2, 0)}


def test_ROBOT_is_not_claimed_on_a_real_photo():
    from ar_wordsearch.preprocess import preprocess_pipeline
    from ar_wordsearch.t2.detector import run_t2
    from ar_wordsearch.t4.lighting import read_binarize
    img = cv2.imread(str(ROOT / "data" / "distance1.jpg"))
    grid = run_t2(img, preprocess_pipeline(img))
    words = [w.strip() for w in open(ROOT / "data" / "words.txt") if w.strip()]
    res = solve_grid(read_binarize(grid.rectified_grid), grid.rows, grid.cols, words,
                     max_substitutions=2)
    assert res.missing() == ["ROBOT"]
    assert len(res.word_matches) == 8


def test_letters_returned_in_input_layout_for_any_orientation():
    letters = make_letters(6, 6, seed=5)
    for k, ch in enumerate("PIXEL"):
        letters[2][k] = ch
    rectified = build_rectified(letters)
    for rot, code in ((180, cv2.ROTATE_180), (90, cv2.ROTATE_90_CLOCKWISE)):
        turned = cv2.rotate(rectified, code)
        res = solve_grid(turned, 6, 6, ["PIXEL"])
        upright = np.rot90(np.array(letters), k={180: 2, 90: -1}[rot])
        agree = np.mean(np.array(res.letters) == upright)
        assert agree > 0.9, (rot, agree)
        word = res.word_matches[0]
        assert all(res.letters[r][c] == ch for (r, c), ch in zip(word.cells, "PIXEL"))


def test_drifted_letter_is_read_whole():
    from ar_wordsearch.t3.glyphs import read_cell_glyph
    cell = 48
    img = np.zeros((3 * cell, 3 * cell), np.uint8)
    cv2.putText(img, "P", (cell + 22, 2 * cell - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 2,
                cv2.LINE_AA)
    rec = LetterRecognizer()
    glyph = read_cell_glyph(img, 1, 1, 3, 3)
    assert glyph is not None
    assert rec.classify(glyph)[0] == "P"


def test_voter_keeps_candidates():
    from ar_wordsearch.t4.stability import LetterVoter
    v = LetterVoter(1, 1)
    v.add([["O"]], np.array([[0.6]]), [[[("O", 0.6), ("Q", 0.58)]]])
    v.add([["Q"]], np.array([[0.7]]), [[[("Q", 0.7), ("O", 0.5)]]])
    cands = v.candidates()[0][0]
    assert [ch for ch, _ in cands] == ["Q", "O"]
    assert abs(cands[0][1] - 0.64) < 1e-6


def test_palindrome_helper():
    from ar_wordsearch.t3.search import is_palindrome
    assert is_palindrome("RADAR")
    assert not is_palindrome("CAMERA")
