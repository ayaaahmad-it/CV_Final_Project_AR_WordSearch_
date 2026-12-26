from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path
from typing import Deque, Optional

import cv2
import numpy as np

from .video_source import VideoSource
from .preprocess import preprocess_pipeline
from .t2.detector import run_t2, draw_warped_with_cells


class FPSCounter:
    def __init__(self, window: int = 30):
        self.times: Deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        now = time.perf_counter()
        self.times.append(now)
        if len(self.times) < 2:
            return 0.0
        dt = self.times[-1] - self.times[0]
        return (len(self.times) - 1) / dt if dt > 0 else 0.0


def run(
    source: str | int = 0,
    snapshot_dir: str = "snapshots",
    scale: float = 0.45,
    max_width: int = 1200,
    mirror: bool = False,
    filter_name: str = "median",
    threshold_name: str = "adaptive",
) -> None:
    snap_path = Path(snapshot_dir)
    snap_path.mkdir(parents=True, exist_ok=True)
    snap_idx = 0

    filters = ["gaussian", "median", "bilateral"]
    thresholds = ["otsu", "adaptive"]
    f_idx = filters.index(filter_name) if filter_name in filters else 1
    t_idx = thresholds.index(threshold_name) if threshold_name in thresholds else 1

    vs = VideoSource(source)
    fps = FPSCounter()
    paused = False
    last_frame: Optional[np.ndarray] = None
    show_panels = True
    display_scale = max(0.15, min(scale, 1.5))

    win = "AR WordSearch | T1 -> T2"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    print("=" * 60)
    print("T1→T2 Pipeline | source =", source, "| mode =", vs.mode)
    print("Keys: q=quit  space=pause  s=snap  f=filter  t=thresh  d=panels  +/-=zoom")
    print("=" * 60)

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

            t0 = time.perf_counter()
            t1 = preprocess_pipeline(
                frame,
                filter_name=filters[f_idx],
                threshold_name=thresholds[t_idx],
                downscale=0.5,
            )
            t1_ms = (time.perf_counter() - t0) * 1000

            t2s = time.perf_counter()
            grid = run_t2(frame, t1)
            t2_ms = (time.perf_counter() - t2s) * 1000

            fps_val = fps.tick()

            display = grid.debug_image if grid.debug_image is not None else frame.copy()
            h, w = display.shape[:2]
            bar_h = 110
            cv2.rectangle(display, (0, 0), (w, bar_h), (20, 20, 20), -1)

            status = f"{grid.rows}x{grid.cols}" if grid.grid_detected else "NO GRID"
            col = (0, 255, 140) if grid.grid_detected else (0, 70, 255)
            lines = [
                f"FPS {fps_val:.1f}  |  Filter: {filters[f_idx]}  |  Thresh: {thresholds[t_idx]}",
                f"T1: {t1_ms:.1f} ms   T2: {t2_ms:.1f} ms   Grid: {status}",
                f"{'PAUSED' if paused else 'LIVE'}  |  snaps: {snap_idx}  |  {grid.message}",
            ]
            for i, txt in enumerate(lines):
                cv2.putText(display, txt, (12, 28 + i * 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                            col if i == 1 else (0, 255, 190), 1, cv2.LINE_AA)

            if show_panels:
                panel_w = w // 4
                binary_c = cv2.cvtColor(t1["binary"], cv2.COLOR_GRAY2BGR)
                ph = min(int(panel_w * binary_c.shape[0] / max(binary_c.shape[1], 1)),
                         (h - bar_h - 20) // 2)
                binary_r = cv2.resize(binary_c, (panel_w, max(ph, 40)))
                y0, x0 = bar_h + 8, w - panel_w - 8
                if x0 > 0 and y0 + binary_r.shape[0] <= h:
                    display[y0:y0 + binary_r.shape[0], x0:x0 + panel_w] = binary_r
                    cv2.putText(display, "T1 binary", (x0 + 6, y0 + 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

                warped_vis = draw_warped_with_cells(grid)
                if warped_vis is not None:
                    wh = min(panel_w + 40, h - y0 - binary_r.shape[0] - 20)
                    wr = cv2.resize(warped_vis, (wh, wh))
                    y1, x1 = y0 + binary_r.shape[0] + 10, w - wh - 8
                    if y1 + wh <= h and x1 > 0:
                        display[y1:y1 + wh, x1:x1 + wh] = wr
                        cv2.putText(display, "T2 warped", (x1 + 6, y1 + 18),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

            if display_scale != 1.0:
                nw = max(320, int(display.shape[1] * display_scale))
                nh = max(240, int(display.shape[0] * display_scale))
                if nw > max_width:
                    r = max_width / nw
                    nw, nh = max_width, int(nh * r)
                shown = cv2.resize(display, (nw, nh), interpolation=cv2.INTER_AREA)
            else:
                shown = display

            cv2.imshow(win, shown)
            key = cv2.waitKey(1 if vs.mode != "images" else 80) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                paused = not paused
            elif key == ord("s"):
                base = snap_path / f"t1t2_{snap_idx:03d}"
                cv2.imwrite(str(base) + "_orig.png", frame)
                cv2.imwrite(str(base) + "_debug.png", display)
                cv2.imwrite(str(base) + "_binary.png", t1["binary"])
                if grid.grid_detected and grid.rectified_grid is not None:
                    cv2.imwrite(str(base) + "_warped.png", grid.rectified_grid)
                    vis = draw_warped_with_cells(grid)
                    if vis is not None:
                        cv2.imwrite(str(base) + "_warped_cells.png", vis)
                print(f"[SNAP] {base}_*")
                snap_idx += 1
            elif key == ord("f"):
                f_idx = (f_idx + 1) % len(filters)
                print(f"[FILTER] {filters[f_idx]}")
            elif key == ord("t"):
                t_idx = (t_idx + 1) % len(thresholds)
                print(f"[THRESH] {thresholds[t_idx]}")
            elif key == ord("d"):
                show_panels = not show_panels
            elif key in (ord("+"), ord("=")):
                display_scale = min(1.5, display_scale + 0.1)
                print(f"[ZOOM] {display_scale:.2f}")
            elif key in (ord("-"), ord("_")):
                display_scale = max(0.15, display_scale - 0.1)
                print(f"[ZOOM] {display_scale:.2f}")
    finally:
        vs.release()
        cv2.destroyAllWindows()
        print("[DONE]")


def main():
    p = argparse.ArgumentParser(description="T1→T2 integrated pipeline")
    p.add_argument("--source", default="0")
    p.add_argument("--scale", type=float, default=0.45)
    p.add_argument("--max-width", type=int, default=1200)
    p.add_argument("--mirror", action="store_true")
    p.add_argument("--snapshots", default="snapshots")
    p.add_argument("--filter", default="median", choices=["gaussian", "median", "bilateral"])
    p.add_argument("--threshold", default="adaptive", choices=["otsu", "adaptive"])
    args = p.parse_args()

    src = args.source
    if not (isinstance(src, int) or (isinstance(src, str) and src.isdigit())):
        path = Path(src)
        if not path.is_absolute() and not path.exists():
            alt = Path(__file__).resolve().parent.parent / src
            if alt.exists():
                src = str(alt)

    if Path(src).is_file() and Path(src).suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
        from tempfile import TemporaryDirectory
        import shutil
        print(f"[INFO] Single image loop: {src}")
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / Path(src).name
            shutil.copy(src, dest)
            run(tmp, args.snapshots, args.scale, args.max_width, args.mirror,
                args.filter, args.threshold)
        return

    run(src, args.snapshots, args.scale, args.max_width, args.mirror,
        args.filter, args.threshold)


if __name__ == "__main__":
    main()
