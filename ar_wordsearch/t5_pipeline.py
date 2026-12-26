from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .preprocess import preprocess_pipeline
from .t2.detector import run_t2
from .t3.recognize import LetterRecognizer, RecognitionResult, solve_grid
from .t3.search import search_words
from .t4.lighting import read_binarize
from .t4.stability import LetterVoter
from .t4.tracker import GridTracker, TrackingState
from .t5.occlusion import OcclusionMask
from .t5.overlay import OverlayLayer, render, render_debug
from .video_source import VideoSource

CELL_PX = 48


def load_words(path: str | Path) -> List[str]:
    p = Path(path)
    if not p.exists():
        alt = Path(__file__).resolve().parent.parent / path
        if alt.exists():
            p = alt
    if not p.exists():
        return []
    # utf-8-sig drops the byte-order mark Notepad may write before the first word
    return [w.strip().upper() for w in p.read_text(encoding="utf-8-sig").splitlines() if w.strip()]


def _resolve_source(src: str) -> str:
    if isinstance(src, int) or (isinstance(src, str) and src.isdigit()):
        return src
    p = Path(src)
    if not p.is_absolute() and not p.exists():
        alt = Path(__file__).resolve().parent.parent / src
        if alt.exists():
            return str(alt)
    return str(p)


class T5Pipeline:

    def __init__(self, words: Sequence[str], cell_px: int = CELL_PX,
                 tracker: Optional[GridTracker] = None,
                 recognizer: Optional[LetterRecognizer] = None,
                 min_conf: float = 0.0, reco_interval: int = 0,
                 preprocess_kwargs: Optional[Dict] = None, max_substitutions: int = 2,
                 verify_interval: int = 10, swap_ratio: float = 0.5,
                 check_interval: int = 60, hide_occluded: bool = True,
                 swap_confirm: int = 3, match_ncc: float = 0.5, recover_tries: int = 3):
        self.words = [w.strip().upper() for w in words if w.strip()]
        self.cell_px = int(cell_px)
        self.tracker = tracker or GridTracker()
        self.recognizer = recognizer or LetterRecognizer()
        self.min_conf = float(min_conf)
        self.max_substitutions = int(max_substitutions)
        self.reco_interval = max(0, int(reco_interval))
        self.verify_interval = max(0, int(verify_interval))
        self.swap_ratio = float(swap_ratio)
        self.layer = OverlayLayer()
        self.occlusion = OcclusionMask()
        self.hide_occluded = bool(hide_occluded)
        self.last_occlusion: Optional[np.ndarray] = None
        self.tracker.exclude_provider = self._occluded_frame_mask
        # A page whose pose was lost is remembered: if the same page is found again
        # its letters and lines come back at once, without a new read.
        self._memory: Optional[Dict] = None
        self.recoveries = 0
        # A swap must be seen on several consecutive checks; lines stay hidden meanwhile.
        self.swap_confirm = max(1, int(swap_confirm))
        self._swap_suspect = 0
        self._frame_shape: Optional[Tuple[int, int]] = None
        self.match_ncc = float(match_ncc)
        self.recover_tries = max(1, int(recover_tries))
        self._recover_left = 0
        self.last_rect_bgr: Optional[np.ndarray] = None
        self.check_interval = max(0, int(check_interval))
        self.corner_errors: List[float] = []
        self._since_check = 0
        self.pre = preprocess_kwargs or dict(
            filter_name="median", threshold_name="adaptive", downscale=0.5
        )

        self.recognition: Optional[RecognitionResult] = None
        self._last_reading: Optional[RecognitionResult] = None
        self.voter: Optional[LetterVoter] = None
        self.locked_rows = 0
        self.locked_cols = 0
        self.warp_w = 0
        self.warp_h = 0
        self.reco_runs = 0
        self.search_runs = 0
        self.search_reused = 0
        self.swaps = 0
        self.reference: Optional[np.ndarray] = None
        self._since_verify = 0
        self.frames = 0
        self.last_grid = None
        self.last_rectified: Optional[np.ndarray] = None
        self._since_reco = 0
        self._fps = 0.0
        self._t_last = time.perf_counter()
        self.frame_times: List[float] = []

    def _warp_dims(self, rows: int, cols: int) -> Tuple[int, int]:
        return max(cols * self.cell_px, 200), max(rows * self.cell_px, 200)

    def _start_read(self, grid) -> None:
        rows = grid.rows if (grid is not None and grid.grid_detected) else 10
        cols = grid.cols if (grid is not None and grid.grid_detected) else 10
        self.locked_rows, self.locked_cols = rows, cols
        self.warp_w, self.warp_h = self._warp_dims(rows, cols)
        self.voter = LetterVoter(rows, cols)

    def _read_frame(self, frame: np.ndarray) -> bool:
        if self.voter is None or self.tracker.blurred:
            return False
        rect_bgr = self.tracker.warp_grid(frame, self.warp_w, self.warp_h)
        if rect_bgr is None:
            return False
        rect_bin = read_binarize(rect_bgr)
        self.last_rectified = rect_bin
        self.last_rect_bgr = rect_bgr
        res = solve_grid(rect_bin, self.locked_rows, self.locked_cols,
                         self.words, self.recognizer, self.min_conf)
        covered = self._covered_cells()
        if covered is not None:
            # never vote with letters read through a hand or pen
            for r, c in zip(*np.nonzero(covered)):
                res.letters[r][c] = "?"
                if res.candidates is not None:
                    res.candidates[r][c] = []
        self.reco_runs += 1
        self.voter.add(res.letters, res.confidence, res.candidates)
        self._since_reco = 0
        return True

    def _signature(self, rect: np.ndarray) -> np.ndarray:
        """Per-cell letter shape used to tell whether a page is the same one.

        Each cell becomes a blurred 8x8 grey patch (tolerant to blur, lighting and a
        few pixels of misalignment). The patch every cell shares - a dark letter in
        the middle of a bright cell - is removed, so what is left tells letters apart.
        """
        rows, cols, k = self.locked_rows, self.locked_cols, 8
        gray = rect if rect.ndim == 2 else cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray.astype(np.float32), (cols * 16, rows * 16),
                          interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(gray, (0, 0), 1.2)
        small = cv2.resize(gray, (cols * k, rows * k), interpolation=cv2.INTER_AREA)
        cells = small.reshape(rows, k, cols, k).transpose(0, 2, 1, 3).reshape(rows, cols, -1)

        def unit(x):
            x = x - x.mean(axis=2, keepdims=True)
            return x / np.maximum(np.linalg.norm(x, axis=2, keepdims=True), 1e-3)

        cells = unit(cells)
        return unit(cells - np.median(cells.reshape(-1, k * k), axis=0))

    def changed_cells(self, frame: np.ndarray, reference: Optional[np.ndarray] = None
                      ) -> Optional[float]:
        reference = self.reference if reference is None else reference
        if reference is None or not self.locked_rows:
            return None
        rect = self.tracker.warp_grid(frame, self.warp_w, self.warp_h)
        if rect is None:
            return None
        sig = self._signature(rect)
        if sig.shape != reference.shape:
            return 1.0
        changed = np.sum(sig * reference, axis=2) < self.match_ncc
        covered = self._covered_cells()
        if covered is not None and covered.shape == changed.shape and (~covered).any():
            changed = changed[~covered]
        return float(np.mean(changed))

    def _covered_cells(self) -> Optional[np.ndarray]:
        cells = self.occlusion.cells
        if (cells is None or not cells.any()
                or cells.shape != (self.locked_rows, self.locked_cols)):
            return None
        return cells

    def _occluded_frame_mask(self) -> Optional[np.ndarray]:
        cells = self._covered_cells()
        if cells is None or self._frame_shape is None:
            return None
        n = self.occlusion.n
        w, h = self.locked_cols * n, self.locked_rows * n
        _, H_inv = self.tracker.homography(w, h)
        if H_inv is None:
            return None
        grid = np.repeat(np.repeat(cells.astype(np.uint8) * 255, n, axis=0), n, axis=1)
        fh, fw = self._frame_shape
        mask = cv2.warpPerspective(grid, H_inv, (fw, fh), flags=cv2.INTER_NEAREST)
        return cv2.dilate(mask, np.ones((9, 9), np.uint8))

    def _try_recover(self, frame: np.ndarray, grid) -> bool:
        """Same page found again after the pose was lost: restore it without reading.

        The grid size of the remembered page is used, because a hand over the page
        can make the new detection count rows wrongly. A few sharp frames are tried
        before falling back to a fresh read of what is now taken as a new page.
        """
        mem = self._memory
        detected_dims = (self.locked_rows, self.locked_cols)
        self.locked_rows, self.locked_cols = mem["rows"], mem["cols"]
        self.warp_w, self.warp_h = self._warp_dims(mem["rows"], mem["cols"])
        self.occlusion.restore(mem["occlusion"])
        rect = self.occlusion._warp(frame, self.tracker) if self.occlusion.reference else None
        if rect is not None:
            self.occlusion.cells = self.occlusion.detect(rect)
        changed = self.changed_cells(frame, reference=mem["reference"])
        if changed is None or changed >= self.swap_ratio:
            self.occlusion.reset()
            self._recover_left -= 1
            if self._recover_left <= 0:
                self._memory = None
                self._start_read(grid)
            else:
                self.locked_rows, self.locked_cols = detected_dims
                self.warp_w, self.warp_h = self._warp_dims(*detected_dims)
            return False
        self._memory = None
        self.reference = mem["reference"]
        self.voter = mem["voter"]
        self.recognition = self._last_reading = mem["recognition"]
        while self.tracker.state == TrackingState.READ:
            self.tracker.advance_read()
        self._since_verify = 0
        self.recoveries += 1
        return True

    def _check_swap(self, frame: np.ndarray) -> None:
        self._since_verify += 1
        if self.verify_interval == 0 or self.tracker.blurred:
            return
        if not self.tracker.is_steady and not self._swap_suspect:
            return
        sudden = self.tracker.points_lost_now >= 0.1 or self.tracker.refresh_pending
        if self._since_verify < self.verify_interval and not sudden and not self._swap_suspect:
            return
        self._since_verify = 0
        changed = self.changed_cells(frame)
        if changed is None or changed <= self.swap_ratio:
            self._swap_suspect = 0
            return
        self._swap_suspect += 1
        if self._swap_suspect >= self.swap_confirm:
            self.swaps += 1
            self.tracker.reset()
            self._forget_page()
            self._memory = None

    def _finalize_read(self) -> None:
        if self.voter is None:
            return
        letters, conf = self.voter.result()
        candidates = self.voter.candidates()
        if self.last_rect_bgr is not None:
            self.reference = self._signature(self.last_rect_bgr)
        self._since_verify = 0
        prev = self.recognition or self._last_reading
        if prev is not None and prev.letters == letters:
            self.search_reused += 1
            prev.confidence, prev.candidates = conf, candidates
            self.recognition = self._last_reading = prev
            return
        self.search_runs += 1
        results = search_words(letters, self.words, confidence=conf, candidates=candidates,
                               max_substitutions=self.max_substitutions, min_conf=self.min_conf)
        self.recognition = RecognitionResult(
            letters=letters, confidence=conf,
            word_matches=[r.best for r in results if r.found], word_results=results,
            rows=self.locked_rows, cols=self.locked_cols, candidates=candidates,
        )
        self._last_reading = self.recognition

    def _forget_page(self) -> None:
        reading = self.recognition or self._last_reading
        if reading is not None and self.reference is not None and self.locked_rows:
            self._memory = {"rows": self.locked_rows, "cols": self.locked_cols,
                            "reference": self.reference, "recognition": reading,
                            "voter": self.voter, "occlusion": self.occlusion.state()}
        self._swap_suspect = 0
        self.occlusion.reset()
        self.recognition = None
        self.voter = None
        self.reference = None

    def _clear(self) -> None:
        self._memory = None
        self._swap_suspect = 0
        self.occlusion.reset()
        self.recognition = None
        self._last_reading = None
        self.reference = None
        self.voter = None
        self.locked_rows = self.locked_cols = 0
        self.warp_w = self.warp_h = 0
        self.last_rectified = None
        self.last_rect_bgr = None

    def reset(self) -> None:
        self.tracker.reset()
        self._clear()

    def step(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict]:
        self.frames += 1
        self._frame_shape = frame.shape[:2]
        t_frame = time.perf_counter()
        now = t_frame
        dt = now - self._t_last
        self._t_last = now
        if dt > 0:
            self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt) if self._fps else 1.0 / dt

        grid = None
        detected = None
        if self.tracker.wants_detection:
            t1 = preprocess_pipeline(frame, **self.pre)
            grid = run_t2(frame, t1)
            self.last_grid = grid
            if grid.grid_detected:
                detected = grid.grid_corners

        prev_state = self.tracker.state
        if (detected is not None and prev_state == TrackingState.TRACK
                and self.tracker.corners is not None):
            err = np.linalg.norm(self.tracker.corners - np.asarray(detected, np.float32).reshape(4, 2),
                                 axis=1)
            self.corner_errors.append(float(err.max()))
        state = self.tracker.update(frame, detected)

        if state == TrackingState.READ and prev_state != TrackingState.READ:
            self._start_read(grid if grid is not None else self.last_grid)
            self._recover_left = self.recover_tries

        if state == TrackingState.READ:
            if self._memory is not None and self.tracker.ready_to_read:
                self._try_recover(frame, grid if grid is not None else self.last_grid)
            elif self.tracker.ready_to_read and self._read_frame(frame):
                if self.tracker.advance_read() == TrackingState.TRACK:
                    self._finalize_read()
                    self.occlusion.set_reference(frame, self.tracker,
                                                 self.locked_rows, self.locked_cols)
        elif state == TrackingState.TRACK and self.locked_rows:
            self._check_swap(frame)
            self._since_check += 1
            if self.check_interval and self._since_check >= self.check_interval:
                self._since_check = 0
                self.tracker.request_detection()
            if (self.reco_interval > 0 and self.tracker.state == TrackingState.TRACK
                    and self.occlusion.covered_share < 0.5):
                self._since_reco += 1
                if self._since_reco >= self.reco_interval and self._read_frame(frame):
                    self._finalize_read()
        if state == TrackingState.LOST and prev_state != TrackingState.LOST:
            self._forget_page()

        wp_w = self.warp_w or (self.locked_cols * self.cell_px if self.locked_cols else 1)
        wp_h = self.warp_h or (self.locked_rows * self.cell_px if self.locked_rows else 1)
        occ = None
        if self.hide_occluded and self.tracker.is_reliable and self.recognition is not None:
            occ = self.occlusion.compute(frame, self.tracker, skip=self.tracker.blurred)
            if self._swap_suspect and occ is not None:
                occ = np.ones_like(occ)
        self.last_occlusion = occ
        annotated, info = render(frame, self.tracker, self.recognition,
                                 max(int(wp_w), 1), max(int(wp_h), 1), fps=self._fps,
                                 layer=self.layer, occlusion=occ)
        info["corner_error"] = self.corner_errors[-1] if self.corner_errors else None
        self.frame_times.append(time.perf_counter() - t_frame)
        return annotated, info

    def debug_panel(self, frame: np.ndarray) -> np.ndarray:
        wp_w = max(int(self.warp_w or 1), 1)
        wp_h = max(int(self.warp_h or 1), 1)
        extra = {"corner err": (f"{self.corner_errors[-1]:.1f} px" if self.corner_errors
                                else "-"),
                 "canvas": f"{self.layer.rebuilds} rebuilds",
                 "searches": self.search_runs, "swaps": self.swaps}
        return render_debug(frame, self.tracker, self.recognition, wp_w, wp_h,
                            rectified=self.last_rectified, extra=extra,
                            occlusion=self.last_occlusion)


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _stats(times: Sequence[float]) -> Dict:
    if not times:
        return {"fps_median": 0.0, "fps_mean": 0.0, "ms_median": 0.0}
    ms = np.array([t * 1000.0 for t in times], np.float64)
    return {
        "fps_median": float(1000.0 / np.median(ms)),
        "fps_mean": float(1000.0 / ms.mean()),
        "ms_median": float(np.median(ms)),
    }


def run_headless(source: str, words: Sequence[str], out_dir: str,
                 repeats: int = 6, cell_px: int = CELL_PX, min_conf: float = 0.0,
                 reco_interval: int = 0, mirror: bool = False) -> Dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    resolved = _resolve_source(source)
    pipe = T5Pipeline(words, cell_px=cell_px, min_conf=min_conf, reco_interval=reco_interval)
    last_ann = last_info = last_grid = None
    first_overlay_saved = False
    idx = 0

    src_path = Path(resolved)
    if src_path.is_file() and src_path.suffix.lower() in _IMAGE_EXTS:
        img = cv2.imread(str(src_path))
        frames = [img] * max(1, repeats)
        for frame in frames:
            if frame is None:
                break
            if mirror:
                frame = cv2.flip(frame, 1)
            ann, info = pipe.step(frame)
            last_ann, last_info, last_grid = ann, info, pipe.last_grid
            if info["reliable"] and not first_overlay_saved:
                cv2.imwrite(str(out / f"{src_path.stem}_overlay.png"), ann)
                first_overlay_saved = True
            idx += 1
    else:
        vs = VideoSource(resolved)
        limit = repeats if vs.mode == "images" else None
        writer = None
        try:
            while True:
                ok, frame = vs.read()
                if not ok or frame is None:
                    break
                if mirror:
                    frame = cv2.flip(frame, 1)
                ann, info = pipe.step(frame)
                if vs.mode == "video":
                    if writer is None:
                        writer = cv2.VideoWriter(str(out / f"{src_path.stem}_ar.mp4"),
                                                 cv2.VideoWriter_fourcc(*"mp4v"), vs.fps_hint,
                                                 (ann.shape[1], ann.shape[0]))
                    writer.write(ann)
                last_ann, last_info, last_grid = ann, info, pipe.last_grid
                if info["reliable"] and not first_overlay_saved:
                    cv2.imwrite(str(out / f"{src_path.stem}_overlay.png"), ann)
                    first_overlay_saved = True
                idx += 1
                if limit is not None and idx >= limit:
                    break
        finally:
            vs.release()
            if writer is not None:
                writer.release()

    if last_ann is not None:
        cv2.imwrite(str(out / f"{src_path.stem}_last.png"), last_ann)
    if pipe.last_rectified is not None:
        cv2.imwrite(str(out / f"{src_path.stem}_rectified.png"), pipe.last_rectified)

    perf = _stats(pipe.frame_times)
    summary = {
        "source": str(source),
        "frames": idx,
        "reco_runs": pipe.reco_runs,
        "state": last_info["state"] if last_info else "LOST",
        "words": last_info["words"] if last_info else [],
        "not_found": pipe.recognition.missing() if pipe.recognition else list(pipe.words),
        "word_report": pipe.recognition.report() if pipe.recognition else [],
        "drawn_words": last_info["drawn_words"] if last_info else [],
        "overlay_cells": last_info["overlay_cells"] if last_info else 0,
        "reprojection_error": round(float(last_info["reprojection_error"]), 3) if last_info else 0.0,
        "detection_ratio": round(float(pipe.tracker.detection_ratio), 4),
        "search_runs": pipe.search_runs,
        "corner_error_median_px": (round(float(np.median(pipe.corner_errors)), 2)
                                   if pipe.corner_errors else None),
        "swaps": pipe.swaps,
        "blur_skipped": int(pipe.tracker.blur_skipped),
        "fps_median": round(perf["fps_median"], 2),
        "grid": (f"{last_grid.rows}x{last_grid.cols}" if last_grid and last_grid.grid_detected else "none"),
        "out_dir": str(out),
    }
    return summary


def run_live(source: str, words: Sequence[str], snapshot_dir: str = "snapshots_t5",
             scale: float = 0.6, max_width: int = 1280, mirror: bool = False,
             cell_px: int = CELL_PX, min_conf: float = 0.0, reco_interval: int = 0,
             debug: bool = False, loop: bool = False) -> None:
    snap_path = Path(snapshot_dir)
    snap_path.mkdir(parents=True, exist_ok=True)
    vs = VideoSource(_resolve_source(source), loop_video=loop)
    pipe = T5Pipeline(words, cell_px=cell_px, min_conf=min_conf, reco_interval=reco_interval)

    win = "AR WordSearch | T1->T5"
    dbg_win = "AR WordSearch | debug"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    if debug:
        cv2.namedWindow(dbg_win, cv2.WINDOW_NORMAL)
    paused = False
    last_frame = None
    snap_idx = 0
    display_scale = max(0.15, min(scale, 1.5))

    print("=" * 64)
    print("T1->T5 AR pipeline | source =", source, "| mode =", vs.mode)
    print("Keys: q=quit  space=pause  s=snap  r=reset  +/-=zoom  d=debug")
    print("=" * 64)
    try:
        while True:
            if not paused:
                ok, frame = vs.read()
                if not ok or frame is None:
                    print("[INFO] End of stream")
                    break
                last_frame = frame.copy()
            else:
                if last_frame is None:
                    continue
                frame = last_frame.copy()
            if mirror:
                frame = cv2.flip(frame, 1)

            ann, info = pipe.step(frame)

            if display_scale != 1.0:
                nw = max(320, int(ann.shape[1] * display_scale))
                nh = max(240, int(ann.shape[0] * display_scale))
                if nw > max_width:
                    r = max_width / nw
                    nw, nh = max_width, int(nh * r)
                shown = cv2.resize(ann, (nw, nh), interpolation=cv2.INTER_AREA)
            else:
                shown = ann

            cv2.imshow(win, shown)
            if debug:
                cv2.imshow(dbg_win, pipe.debug_panel(frame))
            key = cv2.waitKey(1 if vs.mode not in ("images", "image") else 60) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                paused = not paused
            elif key == ord("r"):
                pipe.reset()
                print("[RESET] tracker + recognition cleared")
            elif key == ord("d"):
                debug = not debug
                if debug:
                    cv2.namedWindow(dbg_win, cv2.WINDOW_NORMAL)
                else:
                    cv2.destroyWindow(dbg_win)
            elif key == ord("s"):
                base = snap_path / f"t5_{snap_idx:03d}"
                cv2.imwrite(str(base) + "_orig.png", frame)
                cv2.imwrite(str(base) + "_ar.png", ann)
                print(f"[SNAP] {base}_*")
                snap_idx += 1
            elif key in (ord("+"), ord("=")):
                display_scale = min(1.5, display_scale + 0.1)
            elif key in (ord("-"), ord("_")):
                display_scale = max(0.15, display_scale - 0.1)
    finally:
        vs.release()
        cv2.destroyAllWindows()
        print("[DONE] T5 pipeline closed")
        print(f"[PERF] detection ratio {pipe.tracker.detection_ratio*100:.1f}%  "
              f"median {_stats(pipe.frame_times)['ms_median']:.1f} ms/frame")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="T1->T5 AR Word Search pipeline")
    p.add_argument("--source", default="0", help="camera index, video file, image or image folder")
    p.add_argument("--words", default="data/words.txt", help="word list file")
    p.add_argument("--scale", type=float, default=0.6)
    p.add_argument("--max-width", type=int, default=1280)
    p.add_argument("--mirror", action="store_true",
                   help="mirror the input (front camera); overlays stay aligned")
    p.add_argument("--debug", action="store_true", help="open the debug panel")
    p.add_argument("--loop", action="store_true", help="replay a video file from the start")
    p.add_argument("--snapshots", default="snapshots_t5")
    p.add_argument("--min-conf", type=float, default=0.0,
                   help="reject word cells whose recognition confidence is below this")
    p.add_argument("--reco-interval", type=int, default=10,
                   help="frames between letter re-reads while tracking, so each cell's "
                        "letter is voted over many sharp frames (0 = read only on lock)")
    p.add_argument("--headless", action="store_true", help="process without a window, save frames")
    p.add_argument("--out", default="artifacts_t5", help="headless output directory")
    p.add_argument("--repeats", type=int, default=8, help="headless frames for a still image")
    p.add_argument("--json", default="", help="write the headless summary as JSON")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)

    words = load_words(args.words)
    if not words:
        wp = Path(args.words)
        missing = not wp.exists() and not (Path(__file__).resolve().parent.parent / wp).exists()
        reason = "file not found" if missing else "file is empty"
        print(f"[WARN] no words loaded from {args.words} ({reason})")

    if args.headless:
        summary = run_headless(
            args.source, words, args.out, repeats=args.repeats,
            min_conf=args.min_conf, reco_interval=args.reco_interval, mirror=args.mirror,
        )
        print("[T5 SUMMARY]")
        for k, v in summary.items():
            print(f"  {k}: {v}")
        if args.json:
            Path(args.json).write_text(json.dumps(summary, indent=2))
            print(f"[JSON] {args.json}")
        return

    run_live(args.source, words, snapshot_dir=args.snapshots, scale=args.scale,
             max_width=args.max_width, mirror=args.mirror, debug=args.debug,
             min_conf=args.min_conf, reco_interval=args.reco_interval, loop=args.loop)


if __name__ == "__main__":
    main()
