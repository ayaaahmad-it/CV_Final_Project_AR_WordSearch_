import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ar_wordsearch.t4.lighting import normalize_lighting, read_binarize
from ar_wordsearch.t4.stability import LetterVoter, is_motion_blurred
from ar_wordsearch.t4.tracker import GridTracker, TrackingState

CORNERS = np.array([[40, 40], [420, 40], [420, 330], [40, 330]], np.float32)


def make_scene(shift=(0, 0), w=480, h=360, seed=0, cover=None):
    img = np.zeros((h, w), np.uint8)
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for r in range(6):
        for c in range(6):
            cv2.putText(img, letters[(r * 6 + c) % 26],
                        (60 + c * 60 + shift[0], 60 + r * 50 + shift[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2, cv2.LINE_AA)
    rng = np.random.default_rng(seed)
    img = cv2.add(img, rng.integers(0, 40, (h, w), dtype=np.uint8))
    if cover is not None:
        x1, y1, x2, y2 = cover
        img[y1:y2, x1:x2] = 30
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def occluded_scene():
    img = make_scene()
    rng = np.random.default_rng(7)
    noise = rng.integers(0, 255, (290, 400), dtype=np.uint8)
    img[40:330, 40:440] = cv2.cvtColor(noise, cv2.COLOR_GRAY2BGR)
    return img


def locked_tracker(lock_frames=1, read_frames=1, **kw):
    tr = GridTracker(lock_frames=lock_frames, read_frames=read_frames, **kw)
    frame = make_scene()
    tr.update(frame, CORNERS)
    tr.update(frame, CORNERS)
    for _ in range(read_frames):
        tr.advance_read()
    assert tr.state == TrackingState.TRACK
    return tr, frame


def test_five_states_exist():
    assert {s.value for s in TrackingState} == {"SEARCH", "LOCK", "READ", "TRACK", "LOST"}


def test_state_machine_lifecycle():
    tr = GridTracker(lock_frames=2, lost_frames=3, read_frames=2)
    frame = make_scene()
    assert tr.state == TrackingState.SEARCH
    assert tr.wants_detection and not tr.is_reliable

    assert tr.update(frame, CORNERS) == TrackingState.LOCK
    assert tr.update(frame, CORNERS) == TrackingState.READ
    assert tr.is_reliable
    assert tr.advance_read() == TrackingState.READ
    assert tr.advance_read() == TrackingState.TRACK

    covered = occluded_scene()
    states = [tr.update(covered, None) for _ in range(4)]
    assert states[0] == TrackingState.LOST
    assert tr.state == TrackingState.SEARCH
    assert not tr.is_reliable and tr.corners is None
    tr2, _ = locked_tracker()
    tr2.update(covered, None)
    assert tr2.state == TrackingState.LOST and tr2.wants_detection
    assert tr2.update(frame, CORNERS) == TrackingState.LOCK


def test_detection_ratio_below_20_percent():
    tr = GridTracker(lock_frames=2, read_frames=2)
    frames, runs = 60, 0
    for i in range(frames):
        frame = make_scene(shift=(i // 6, i // 9))
        detected = CORNERS + np.array([[i // 6, i // 9]] * 4, np.float32)
        if tr.wants_detection:
            runs += 1
            tr.update(frame, detected)
        else:
            tr.update(frame, None)
        if tr.state == TrackingState.READ:
            tr.advance_read()
    assert runs / frames < 0.20, f"detection ratio {runs/frames:.2%}"
    assert tr.detection_ratio < 0.20


def test_optical_flow_keeps_pose_aligned():
    tr, frame = locked_tracker(alpha=1.0)
    shift = np.array([12, 7], np.float32)
    moved = make_scene(shift=(12, 7))
    state = tr.update(moved, None)
    assert state == TrackingState.TRACK, f"state={state}"
    err = np.max(np.linalg.norm(tr.corners - (CORNERS + shift), axis=1))
    assert err < 2.0, f"corner error {err:.2f}px"
    assert tr.reprojection_error < 1.0
    assert tr.inlier_ratio > 0.8


def test_occlusion_hides_pose():
    tr, frame = locked_tracker()
    covered = occluded_scene()
    states = [tr.update(covered, None) for _ in range(3)]
    assert tr.state in (TrackingState.SEARCH, TrackingState.LOST), states
    assert not tr.is_reliable


def test_motion_blur_frame_is_skipped():
    tr, frame = locked_tracker()
    blurred = cv2.GaussianBlur(frame, (31, 31), 0)
    blurred = cv2.filter2D(blurred, -1, np.ones((1, 25), np.float32) / 25.0)
    before = tr.corners.copy()
    tr.update(blurred, None)
    assert tr.blurred
    assert np.allclose(before, tr.corners, atol=0.5)


def test_smoothing_reduces_jitter():
    tr = GridTracker(lock_frames=10_000, alpha=0.5)
    rng = np.random.default_rng(0)
    frame = make_scene()
    raw, smooth = [], []
    for _ in range(120):
        noisy = CORNERS + rng.normal(0, 5.0, CORNERS.shape).astype(np.float32)
        tr.update(frame, noisy)
        raw.append(float(noisy[0, 0]))
        smooth.append(float(tr.corners[0, 0]))
    assert np.std(smooth[10:]) < 0.7 * np.std(raw[10:])


def test_smoothing_follows_motion():
    tr = GridTracker(lock_frames=10_000, alpha=0.5)
    frame = make_scene()
    for step in range(60):
        tr.update(frame, CORNERS + np.array([[step * 2, 0]] * 4, np.float32))
    assert abs(tr.corners[0, 0] - (40 + 59 * 2)) < 8.0


def test_homography_maps_corners_to_warp():
    tr = GridTracker(lock_frames=1, alpha=1.0)
    tr.update(make_scene(), CORNERS)
    w = h = 320
    H, H_inv = tr.homography(w, h)
    assert H is not None and H_inv is not None
    dst = cv2.perspectiveTransform(CORNERS.reshape(-1, 1, 2), H).reshape(-1, 2)
    expected = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    assert np.allclose(dst, expected, atol=1e-2)
    back = cv2.perspectiveTransform(dst.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
    assert np.allclose(back, CORNERS, atol=1e-1)


def test_lost_homography_none():
    tr = GridTracker()
    H, H_inv = tr.homography(320, 320)
    assert H is None and H_inv is None


def test_warp_grid_uses_tracked_pose():
    tr, frame = locked_tracker()
    warp = tr.warp_grid(frame, 300, 240)
    assert warp is not None and warp.shape[:2] == (240, 300)


def test_motion_blur_gate():
    sharp = make_scene()
    blurred = cv2.GaussianBlur(sharp, (35, 35), 0)
    assert not is_motion_blurred(cv2.cvtColor(sharp, cv2.COLOR_BGR2GRAY), 60.0)
    assert is_motion_blurred(cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY), 60.0)


def test_letter_voter_majority():
    voter = LetterVoter(2, 2)
    conf = np.ones((2, 2), np.float32)
    voter.add([list("AB"), list("CD")], conf)
    voter.add([list("AB"), list("CD")], conf)
    voter.add([list("AQ"), list("CD")], conf)
    letters, share = voter.result()
    assert letters == [list("AB"), list("CD")]
    assert share[0, 0] == pytest.approx(1.0)


def test_lighting_chain_flattens_gradient():
    gray = np.tile(np.linspace(40, 220, 320, dtype=np.uint8), (240, 1))
    frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    flat = normalize_lighting(frame)
    assert flat.shape == gray.shape
    row_std_before = np.std(gray[120].astype(np.float32))
    row_std_after = np.std(flat[120].astype(np.float32))
    assert row_std_after < row_std_before
    binary = read_binarize(frame)
    assert binary.dtype == np.uint8 and binary.shape == gray.shape


def test_tracked_pose_does_not_drift():
    tr, frame = locked_tracker(alpha=0.5)
    path = [(0, 0), (4, 2), (8, 4), (12, 6), (8, 4), (4, 2), (0, 0)] * 4
    for sx, sy in path:
        assert tr.update(make_scene(shift=(sx, sy)), None) == TrackingState.TRACK
    err = np.max(np.linalg.norm(tr.raw_corners - CORNERS, axis=1))
    assert err < 1.0, f"drift {err:.2f}px"


def test_hand_over_a_quarter_of_the_cells_keeps_tracking():
    from ar_wordsearch.t4_experiments import example_page, run_occlusion
    row = run_occlusion(example_page(), depths=(0.45,), frames=50, enter=15)[0]
    assert row["cells_covered_max"] >= 0.25
    assert row["tracked_share"] == 1.0
    assert row["drift_max_px"] < 2.0
    assert row["words_shown"] == 8


def test_read_waits_for_a_steady_sharp_page():
    tr = GridTracker(lock_frames=1, read_frames=3)
    frame = make_scene()
    tr.update(frame, CORNERS)
    tr.update(frame, CORNERS)
    assert tr.state == TrackingState.READ
    tr.update(make_scene(shift=(14, 0)), None)
    assert not tr.is_steady and not tr.ready_to_read
    tr.update(make_scene(shift=(14, 0)), None)
    assert tr.ready_to_read
    blurred = cv2.GaussianBlur(make_scene(shift=(14, 0)), (31, 31), 0)
    tr.update(blurred, None)
    assert tr.blurred and not tr.ready_to_read


def test_long_blur_hides_overlay_then_drops_pose():
    tr, frame = locked_tracker()
    blurred = cv2.GaussianBlur(frame, (31, 31), 0)
    seen = []
    for _ in range(tr.max_blur_frames + 1):
        tr.update(blurred, None)
        seen.append(tr.is_reliable)
    assert seen[:2] == [True, True] and not any(seen[2:])
    assert tr.state == TrackingState.LOST


def _pipe_scene():
    from ar_wordsearch.t4_experiments import (camera_homography, example_page, render,
                                              table_background)
    page = example_page()
    M = camera_homography(page, tilt_x=10, height_frac=0.85)
    bg = table_background()
    frame = render(page, M, bg, np.random.default_rng(0), noise=0.0)
    return page, frame, bg


def test_blurred_frames_are_never_read():
    from ar_wordsearch.t5_pipeline import T5Pipeline
    page, frame, _ = _pipe_scene()
    blurred = cv2.filter2D(frame, -1, np.ones((1, 25), np.float32) / 25.0)
    pipe = T5Pipeline(page.words)
    reads_on_blur = 0
    for i in range(12):
        f = blurred if i % 2 else frame
        before = pipe.reco_runs
        pipe.step(f)
        if f is blurred and pipe.reco_runs > before:
            reads_on_blur += 1
    assert reads_on_blur == 0
    assert pipe.reco_runs == pipe.tracker.read_frames


def test_same_page_comes_back_without_a_new_read():
    from ar_wordsearch.t5_pipeline import T5Pipeline
    page, frame, bg = _pipe_scene()
    pipe = T5Pipeline(page.words)
    for f in [frame] * 10 + [bg] * 15 + [frame] * 12:
        _, info = pipe.step(f)
    assert pipe.tracker.state == TrackingState.TRACK
    assert pipe.recoveries == 1
    assert pipe.reco_runs == pipe.tracker.read_frames
    assert pipe.search_runs == 1
    assert len(info["drawn_words"]) == 8


def test_different_page_after_loss_is_read_again():
    from ar_wordsearch.t5_pipeline import T5Pipeline
    page, frame, bg = _pipe_scene()
    pipe = T5Pipeline(page.words)
    for f in [frame] * 10 + [bg] * 15:
        pipe.step(f)
    other = cv2.flip(frame, 1)  # same grid frame, letters mirrored: not the same page
    for f in [other] * 12:
        pipe.step(f)
    assert pipe.recoveries == 0
    assert pipe.reco_runs > pipe.tracker.read_frames


def test_paper_swap_is_detected():
    from ar_wordsearch.t4_experiments import example_page, run_swap
    row = run_swap(example_page(), frames=70, modes=("in_place",))[0]
    assert row["new_page_correct"], row
    assert row["swaps_detected_by_content_check"] == 1
    assert row["frames_with_wrong_overlay"] == 0


def test_ink_polarity_not_fooled_by_shadow():
    from ar_wordsearch.t4.lighting import ink_is_bright
    letters = np.full((240, 480), 230, np.uint8)
    for k, ch in enumerate("ABCDEFGH"):
        cv2.putText(letters, ch, (10 + 58 * k, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 30, 3)
    shaded = (letters * np.where(np.arange(480) < 300, 0.35, 1.0)[None, :]).astype(np.uint8)
    assert not ink_is_bright(letters) and not ink_is_bright(shaded)
    assert ink_is_bright(255 - letters) and ink_is_bright(255 - shaded)
