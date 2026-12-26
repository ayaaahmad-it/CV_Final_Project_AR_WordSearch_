import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ar_wordsearch.t3.recognize import RecognitionResult
from ar_wordsearch.t3.search import WordMatch
from ar_wordsearch.t4.tracker import GridTracker, TrackingState
from ar_wordsearch.t5.projection import ARProjector
from ar_wordsearch.t5.overlay import render
from ar_wordsearch.t5_pipeline import T5Pipeline, load_words

DATA = ROOT / "data"
EXAMPLE = DATA / "example_1.png"
SQUARE = np.array([[50, 50], [350, 50], [350, 350], [50, 350]], np.float32)


def _textured_frame(size=400):
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 90, (size, size, 3), dtype=np.uint8)
    cv2.putText(frame, "ABCDEF", (70, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    return frame


def _locked_tracker(alpha=1.0):
    tr = GridTracker(lock_frames=1, read_frames=1, alpha=alpha)
    frame = _textured_frame()
    tr.update(frame, SQUARE)
    tr.update(frame, SQUARE)
    tr.advance_read()
    return tr


def _dummy_recognition(word="CAT", cells=((0, 0), (0, 1), (0, 2)), rows=4, cols=4):
    letters = [["?" for _ in range(cols)] for _ in range(rows)]
    return RecognitionResult(
        letters=letters,
        confidence=np.ones((rows, cols), np.float32),
        word_matches=[WordMatch(word=word, cells=list(cells))],
        rows=rows,
        cols=cols,
    )


def test_projector_roundtrip_known_homography():
    warp_w = warp_h = 320
    dst = np.array([[0, 0], [warp_w - 1, 0], [warp_w - 1, warp_h - 1], [0, warp_h - 1]], np.float32)
    H = cv2.getPerspectiveTransform(SQUARE, dst)
    H_inv = np.linalg.inv(H)
    proj = ARProjector(H_inv, warp_w, warp_h, rows=4, cols=4)

    for r in range(4):
        for c in range(4):
            pt_orig = proj.cell_center_orig(r, c)
            back = cv2.perspectiveTransform(pt_orig.reshape(1, 1, 2), H).reshape(2)
            expected = np.array([(c + 0.5) * proj.cell_w, (r + 0.5) * proj.cell_h])
            assert np.allclose(back, expected, atol=1e-2)


def test_render_hides_overlays_when_lost():
    tr = GridTracker()
    rec = _dummy_recognition()
    frame = np.full((400, 400, 3), 128, np.uint8)
    out, info = render(frame, tr, rec, 192, 192)
    assert info["reliable"] is False
    assert info["overlay_cells"] == 0
    assert info["drawn_words"] == []
    assert "SEARCH" in info["status_lines"][0]
    assert "CAT" in info["status_lines"][1]


def test_render_draws_on_reliable_pose():
    tr = _locked_tracker()
    rec = _dummy_recognition()
    frame = np.full((400, 400, 3), 128, np.uint8)
    out, info = render(frame, tr, rec, 192, 192)
    assert info["reliable"] is True
    assert info["overlay_cells"] == 3
    assert "CAT" in info["drawn_words"]
    assert "TRACK" in info["status_lines"][0]

    H, H_inv = tr.homography(192, 192)
    proj = ARProjector(H_inv, 192, 192, rec.rows, rec.cols)
    x, y = proj.cell_center_orig(0, 0)
    x, y = int(round(x)), int(round(y))
    diff = np.abs(out[y, x].astype(np.int16) - frame[y, x].astype(np.int16)).mean()
    assert diff > 10, f"cell (0,0) not tinted (diff={diff})"


@pytest.mark.skipif(not EXAMPLE.exists(), reason="example_1.png not bundled")
def test_full_pipeline_on_example():
    img = cv2.imread(str(EXAMPLE))
    assert img is not None
    words = load_words(DATA / "words.txt")
    pipe = T5Pipeline(words)

    info = None
    for _ in range(8):
        _, info = pipe.step(img)

    assert pipe.reco_runs == pipe.tracker.read_frames, \
        f"T3 ran {pipe.reco_runs} times over {pipe.frames} frames"
    assert pipe.reco_runs < pipe.frames
    assert info["reliable"] is True
    assert info["state"] == "TRACK"
    assert len(info["drawn_words"]) >= 1
    assert pipe.tracker.detection_ratio < 0.6

    from ar_wordsearch.preprocess import preprocess_pipeline
    from ar_wordsearch.t2.detector import run_t2
    t1 = preprocess_pipeline(img, filter_name="median", threshold_name="adaptive", downscale=0.5)
    grid = run_t2(img, t1)
    H, H_inv = pipe.tracker.homography(pipe.warp_w, pipe.warp_h)
    proj = ARProjector(H_inv, pipe.warp_w, pipe.warp_h, pipe.locked_rows, pipe.locked_cols)
    errs = [np.linalg.norm(proj.cell_center_orig(cell.row, cell.col) - np.array(cell.center_orig))
            for cell in grid.cell_map]
    assert float(np.mean(errs)) < 2.0, f"projection error {np.mean(errs):.2f}px"

    annotated, _ = render(img, pipe.tracker, pipe.recognition, pipe.warp_w, pipe.warp_h)
    word_cells = {c for m in pipe.recognition.word_matches for c in m.cells}
    orig = img.astype(np.int16)
    ov = annotated.astype(np.int16)

    def diff_at(r, c):
        x, y = proj.cell_center_orig(r, c)
        x, y = int(round(x)), int(round(y))
        return float(np.abs(ov[y, x] - orig[y, x]).mean())

    word_diffs = [diff_at(r, c) for (r, c) in word_cells]
    non_diffs = [diff_at(r, c) for r in range(pipe.locked_rows) for c in range(pipe.locked_cols)
                 if (r, c) not in word_cells]
    assert np.mean(word_diffs) > 15, f"word cells not tinted (mean={np.mean(word_diffs):.1f})"
    assert np.mean(non_diffs) < 5, f"non-word cells altered (mean={np.mean(non_diffs):.1f})"


def test_overlays_hidden_when_reprojection_error_too_large():
    tr = _locked_tracker()
    tr.reprojection_error = tr.max_reproj_err + 5.0
    rec = _dummy_recognition()
    frame = _textured_frame()
    _, info = render(frame, tr, rec, 192, 192)
    assert info["reliable"] is False
    assert info["overlay_cells"] == 0
    assert info["drawn_words"] == []
    assert info["reprojection_error"] > tr.max_reproj_err


def test_status_bar_reports_state_fps_and_reprojection():
    tr = _locked_tracker()
    tr.reprojection_error = 0.42
    _, info = render(_textured_frame(), tr, _dummy_recognition(), 192, 192, fps=17.5)
    line1, line2, perf = info["status_lines"]
    assert "TRACK" in line1
    assert "CAT" in line2
    assert "FPS 17.5" in perf and "reproj 0.42" in perf


def test_pipeline_reset_and_debug_panel():
    img = cv2.imread(str(EXAMPLE)) if EXAMPLE.exists() else _textured_frame()
    pipe = T5Pipeline(load_words(DATA / "words.txt") if EXAMPLE.exists() else ["CAT"])
    for _ in range(8):
        pipe.step(img)
    assert pipe.recognition is not None
    panel = pipe.debug_panel(img)
    assert panel.ndim == 3 and panel.shape[0] >= img.shape[0]

    pipe.reset()
    assert pipe.tracker.state == TrackingState.SEARCH
    assert pipe.recognition is None and pipe.voter is None
    assert pipe.locked_rows == 0


@pytest.mark.skipif(not EXAMPLE.exists(), reason="example_1.png not bundled")
def test_unified_entry_point_runs_headless(tmp_path):
    import subprocess
    proc = subprocess.run(
        [sys.executable, "-m", "ar_wordsearch", "--source", str(EXAMPLE),
         "--words", str(DATA / "words.txt"), "--headless",
         "--out", str(tmp_path), "--repeats", "8"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=180,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = proc.stdout
    assert "[T5 SUMMARY]" in out
    assert "state: TRACK" in out
    assert "drawn_words:" in out and "'CAMERA'" in out


def test_word_line_is_semi_transparent_and_follows_the_cells():
    tr = _locked_tracker()
    rec = _dummy_recognition(cells=((1, 0), (1, 1), (1, 2), (1, 3)))
    frame = np.full((400, 400, 3), 128, np.uint8)
    out, info = render(frame, tr, rec, 192, 192)
    _, H_inv = tr.homography(192, 192)
    proj = ARProjector(H_inv, 192, 192, 4, 4)
    for c in range(4):
        x, y = proj.cell_center_orig(1, c).round().astype(int)
        px = out[y, x].astype(int)
        assert np.abs(px - 128).max() > 20 and not np.array_equal(px, (60, 200, 60))
    for r in (0, 3):
        x, y = proj.cell_center_orig(r, 1).round().astype(int)
        assert np.array_equal(out[y, x], frame[y, x])


def test_canvas_rebuilt_only_when_results_change():
    from ar_wordsearch.t5.overlay import OverlayLayer
    tr = _locked_tracker()
    layer = OverlayLayer()
    rec = _dummy_recognition()
    for _ in range(5):
        render(_textured_frame(), tr, rec, 192, 192, layer=layer)
    assert layer.rebuilds == 1
    render(_textured_frame(), tr, _dummy_recognition(cells=((2, 0), (2, 1), (2, 2))), 192, 192,
           layer=layer)
    assert layer.rebuilds == 2


def test_occlusion_mask_ignores_shadow_and_finds_a_hand():
    from ar_wordsearch.t5.occlusion import OcclusionMask

    class Fixed:
        def warp_grid(self, frame, w, h):
            return cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)

    page = np.full((240, 240, 3), 235, np.uint8)
    for r in range(6):
        for c in range(6):
            cv2.putText(page, "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[(r * 6 + c) % 26],
                        (c * 40 + 8, r * 40 + 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    occ = OcclusionMask()
    occ.set_reference(page, Fixed(), 6, 6)
    shade = (page * np.linspace(0.4, 1.0, 240)[None, :, None]).astype(np.uint8)
    assert occ.compute(shade, Fixed()).mean() < 0.02
    hand = page.copy()
    hand[:, 160:] = (105, 145, 200)
    m = occ.compute(hand, Fixed())
    n = occ.n
    assert m[:, 4 * n + 4:].mean() > 0.9
    assert m[:, :3 * n].mean() < 0.05


def test_lines_stop_at_the_hand():
    from ar_wordsearch.t4_experiments import example_page
    from ar_wordsearch.t5_experiments import run_occlusion
    rows = run_occlusion(example_page(), depths=(0.45,), frames=45, enter=20)
    unmasked, masked = rows[0], rows[1]
    assert unmasked["line_pixels_on_hand_pct"] > 10
    assert masked["line_pixels_on_hand_pct"] < 1
    assert masked["visible_line_kept_pct"] > 90


def test_status_bar_lists_found_and_missing_words():
    from ar_wordsearch.t3.search import search_words
    tr = _locked_tracker()
    letters = [list("CATX"), list("XXXX"), list("XXXX"), list("XXXX")]
    results = search_words(letters, ["CAT", "DOG"])
    rec = RecognitionResult(letters=letters, confidence=np.ones((4, 4), np.float32),
                            word_matches=[r.best for r in results if r.found],
                            word_results=results, rows=4, cols=4)
    _, info = render(_textured_frame(), tr, rec, 192, 192)
    assert "CAT" in info["status_lines"][1]
    assert "Not found: DOG" in info["status_lines"][1]


def test_projected_grid_corners_match_the_true_corners():
    from ar_wordsearch.t4_experiments import (example_page, moving_pose, render as scene,
                                              table_background)
    from ar_wordsearch.t5_experiments import _corner_err
    page = example_page()
    bg = table_background()
    rng = np.random.default_rng(0)
    pipe = T5Pipeline(page.words)
    errs = []
    for i in range(40):
        M = moving_pose(page, i)
        pipe.step(scene(page, M, bg, rng))
        e = _corner_err(pipe, M, page)
        if e is not None:
            errs.append(e)
    assert len(errs) > 30
    assert np.median(errs) < 2.0, np.median(errs)


def test_snap_to_inner_edge_of_the_border():
    from ar_wordsearch.t2.corners import snap_to_inner_edge
    img = np.full((400, 400), 235, np.uint8)
    cv2.rectangle(img, (50, 50), (349, 349), 0, 8)
    for k in range(5):
        cv2.putText(img, "ABCDE"[k], (80 + 55 * k, 210), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 20, 2)
    outer = np.float32([[46, 46], [353, 46], [353, 353], [46, 353]])
    inner = snap_to_inner_edge(img, outer)
    assert np.abs(inner - np.float32([[54, 54], [345, 54], [345, 345], [54, 345]])).max() < 1.5
    bare = np.full((400, 400), 235, np.uint8)
    assert np.allclose(snap_to_inner_edge(bare, outer), outer)


def test_video_file_ends_and_is_written_back(tmp_path):
    from ar_wordsearch.t5_pipeline import run_headless
    img = cv2.imread(str(EXAMPLE)) if EXAMPLE.exists() else _textured_frame()
    img = cv2.resize(img, (640, 904))
    path = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (640, 904))
    for _ in range(12):
        vw.write(img)
    vw.release()
    summary = run_headless(str(path), load_words(DATA / "words.txt"), str(tmp_path / "out"))
    assert summary["frames"] == 12
    assert (tmp_path / "out" / "clip_ar.mp4").exists()


def test_occlusion_mask_ignores_blur_and_small_misalignment():
    from ar_wordsearch.t5.occlusion import OcclusionMask

    class Fixed:
        def warp_grid(self, frame, w, h):
            return cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)

    page = np.full((240, 240, 3), 235, np.uint8)
    for r in range(6):
        for c in range(6):
            cv2.putText(page, "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[(r * 6 + c) % 26],
                        (c * 40 + 8, r * 40 + 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    occ = OcclusionMask()
    occ.set_reference(page, Fixed(), 6, 6)
    shifted = cv2.warpAffine(page, np.float32([[1, 0, 2], [0, 1, 2]]), (240, 240),
                             borderMode=cv2.BORDER_REPLICATE)
    blurred = cv2.GaussianBlur(shifted, (0, 0), 1.5)
    assert occ.compute(blurred, Fixed()).mean() < 0.02


def test_lines_come_back_when_the_hand_leaves():
    from ar_wordsearch.t4_experiments import (add_hand, example_page, moving_pose, project,
                                              render as scene, table_background)
    page = example_page()
    bg = table_background()
    rng = np.random.default_rng(0)
    pipe = T5Pipeline(page.words)
    during, info = [], {}
    for i in range(80):
        M = moving_pose(page, i)
        frame = scene(page, M, bg, rng)
        if 25 <= i < 50:
            add_hand(frame, project(M, page.grid), 0.4, i, rng)
        _, info = pipe.step(frame)
        if 25 <= i < 50:
            during.append(info)
    assert all(d["reliable"] for d in during), "tracking dropped under the hand"
    assert max(d["covered_share"] for d in during) > 0.2
    assert min(len(d["drawn_words"]) for d in during) >= 4
    assert len(info["drawn_words"]) == 8 and info["covered_share"] == 0.0
    assert pipe.reco_runs == pipe.tracker.read_frames and pipe.swaps == 0
