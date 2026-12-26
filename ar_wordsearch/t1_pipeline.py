from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, Optional

import cv2
import numpy as np

from .video_source import VideoSource
from .preprocess import preprocess_pipeline, psnr, add_motion_blur, add_gaussian_noise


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


def run_live(
    source: str | int = 0,
    filter_name: str = "median",
    threshold_name: str = "adaptive",
    snapshot_dir: str = "snapshots",
    show_debug: bool = True,
    mirror: bool = False,
    scale: float = 0.5,
    max_width: int = 1280,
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
    stage_times: Dict[str, float] = {}
    display_scale = max(0.15, min(scale, 1.5))

    win_name = "T1 - AR WordSearch Pipeline"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    print("=" * 60)
    print("T1 Live Pipeline  |  source =", source, " mode =", vs.mode)
    print(f"Display scale = {display_scale:.2f}  (keys: + / - to change)")
    print("Keys: [q]uit  [space]pause  [s]napshot  [f]ilter  [t]hreshold  [d]ebug  [+/-] zoom")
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

            t0 = time.perf_counter()

            if mirror:
                frame = cv2.flip(frame, 1)

            t_pre = time.perf_counter()
            results = preprocess_pipeline(
                frame,
                filter_name=filters[f_idx],
                threshold_name=thresholds[t_idx],
                downscale=0.5,
            )
            stage_times["preprocess"] = (time.perf_counter() - t_pre) * 1000

            fps_val = fps.tick()
            stage_times["total"] = (time.perf_counter() - t0) * 1000

            display = frame.copy()
            h, w = display.shape[:2]

            bar_h = 90
            cv2.rectangle(display, (0, 0), (w, bar_h), (30, 30, 30), -1)
            lines = [
                f"FPS: {fps_val:.1f}   |   Filter: {filters[f_idx]}   |   Thresh: {thresholds[t_idx]}",
                f"Preprocess: {stage_times.get('preprocess', 0):.1f} ms   |   Total: {stage_times.get('total', 0):.1f} ms",
                f"Mode: {vs.mode}   |   [{'PAUSED' if paused else 'LIVE'}]   |   Snapshots: {snap_idx}",
            ]
            for i, txt in enumerate(lines):
                cv2.putText(
                    display, txt, (10, 25 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 180), 1, cv2.LINE_AA,
                )

            if show_debug:
                binary_c = cv2.cvtColor(results["binary"], cv2.COLOR_GRAY2BGR)
                small = results["downscaled"]
                small_c = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
                panel_w = w // 3
                binary_r = cv2.resize(binary_c, (panel_w, int(h * 0.4)))
                small_r = cv2.resize(small_c, (panel_w, int(h * 0.25)))
                y0 = bar_h + 10
                if y0 + binary_r.shape[0] <= h and panel_w <= w:
                    display[y0:y0 + binary_r.shape[0], w - panel_w:] = binary_r
                y1 = y0 + binary_r.shape[0] + 10
                if y1 + small_r.shape[0] <= h and panel_w <= w:
                    display[y1:y1 + small_r.shape[0], w - panel_w:] = small_r
                cv2.putText(display, "binary", (w - panel_w + 5, y0 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
                cv2.putText(display, "downscaled", (w - panel_w + 5, y1 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

            if display_scale != 1.0:
                new_w = max(320, int(display.shape[1] * display_scale))
                new_h = max(240, int(display.shape[0] * display_scale))
                if new_w > max_width:
                    ratio = max_width / new_w
                    new_w = max_width
                    new_h = int(new_h * ratio)
                shown = cv2.resize(display, (new_w, new_h), interpolation=cv2.INTER_AREA)
            else:
                shown = display

            cv2.imshow(win_name, shown)

            key = cv2.waitKey(1 if vs.mode != "images" else 100) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                paused = not paused
            elif key == ord("s"):
                fname = snap_path / f"snap_{snap_idx:03d}.png"
                cv2.imwrite(str(fname), frame)
                cv2.imwrite(str(snap_path / f"snap_{snap_idx:03d}_bin.png"), results["binary"])
                print(f"[SNAPSHOT] saved {fname}")
                snap_idx += 1
            elif key == ord("f"):
                f_idx = (f_idx + 1) % len(filters)
                print(f"[FILTER] → {filters[f_idx]}")
            elif key == ord("t"):
                t_idx = (t_idx + 1) % len(thresholds)
                print(f"[THRESH] → {thresholds[t_idx]}")
            elif key == ord("d"):
                show_debug = not show_debug
            elif key == ord("r"):
                vs.release()
                vs = VideoSource(source)
                print("[RESET] source re-opened")
            elif key in (ord("+"), ord("=")):
                display_scale = min(1.5, display_scale + 0.1)
                print(f"[ZOOM] scale → {display_scale:.2f}")
            elif key in (ord("-"), ord("_")):
                display_scale = max(0.15, display_scale - 0.1)
                print(f"[ZOOM] scale → {display_scale:.2f}")

    finally:
        vs.release()
        cv2.destroyAllWindows()
        print("[DONE] pipeline closed")


def run_filter_experiment(
    image_path: str,
    out_dir: str = "experiments",
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    noisy = add_gaussian_noise(gray, sigma=20)
    blurred = add_motion_blur(gray, size=17, angle=15)
    both = add_motion_blur(noisy, size=11, angle=0)

    cases = {
        "clean": gray,
        "gaussian_noise": noisy,
        "motion_blur": blurred,
        "noise+blur": both,
    }

    filters = {
        "gaussian": lambda g: cv2.GaussianBlur(g, (5, 5), 1.2),
        "median": lambda g: cv2.medianBlur(g, 5),
        "bilateral": lambda g: cv2.bilateralFilter(g, 9, 75, 75),
    }

    print("\n" + "=" * 70)
    print(f"{'Case':<16} {'Filter':<12} {'PSNR (dB)':>10} {'Time (ms)':>10}")
    print("-" * 70)

    rows = []
    for case_name, degraded in cases.items():
        for fname, func in filters.items():
            t0 = time.perf_counter()
            restored = func(degraded)
            dt = (time.perf_counter() - t0) * 1000
            score = psnr(gray, restored)
            print(f"{case_name:<16} {fname:<12} {score:>10.2f} {dt:>10.2f}")
            rows.append((case_name, fname, score, dt, restored))

    comparison = np.hstack([
        cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(noisy, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(filters["median"](noisy), cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(filters["bilateral"](noisy), cv2.COLOR_GRAY2BGR),
    ])
    cv2.putText(comparison, "orig", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(comparison, "noise", (gray.shape[1] + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(comparison, "median", (2 * gray.shape[1] + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(comparison, "bilateral", (3 * gray.shape[1] + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imwrite(str(out / "filter_comparison.png"), comparison)
    print(f"\n[SAVED] {out / 'filter_comparison.png'}")
    print("=" * 70)


def run_threshold_experiment(image_path: str, out_dir: str = "experiments") -> None:
    from .preprocess import threshold_otsu, threshold_adaptive, apply_median

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    filtered = apply_median(gray)

    otsu = threshold_otsu(filtered)
    adaptive = threshold_adaptive(filtered)

    h, w = gray.shape
    gradient = np.tile(np.linspace(40, 180, w, dtype=np.uint8), (h, 1))
    uneven = cv2.addWeighted(gray, 0.6, gradient, 0.4, 0)
    uneven_f = apply_median(uneven)
    otsu_u = threshold_otsu(uneven_f)
    adaptive_u = threshold_adaptive(uneven_f)

    panel = np.vstack([
        np.hstack([cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
                   cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR),
                   cv2.cvtColor(adaptive, cv2.COLOR_GRAY2BGR)]),
        np.hstack([cv2.cvtColor(uneven, cv2.COLOR_GRAY2BGR),
                   cv2.cvtColor(otsu_u, cv2.COLOR_GRAY2BGR),
                   cv2.cvtColor(adaptive_u, cv2.COLOR_GRAY2BGR)]),
    ])
    labels = ["orig", "Otsu", "Adaptive", "uneven light", "Otsu (fail)", "Adaptive (ok)"]
    cv2.putText(panel, "clean / Otsu / Adaptive", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(panel, "uneven / Otsu / Adaptive", (10, h + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imwrite(str(out / "threshold_comparison.png"), panel)
    print(f"[SAVED] {out / 'threshold_comparison.png'}")


def main():
    parser = argparse.ArgumentParser(description="T1 - Video Pipeline & Preprocessing")
    parser.add_argument("--source", default="0",
                        help="0 (webcam) | video path | image path | folder of images")
    parser.add_argument("--filter", default="median",
                        choices=["gaussian", "median", "bilateral"])
    parser.add_argument("--threshold", default="adaptive",
                        choices=["otsu", "adaptive"])
    parser.add_argument("--snapshots", default="snapshots")
    parser.add_argument("--mirror", action="store_true",
                        help="mirror webcam image")
    parser.add_argument("--scale", type=float, default=0.45,
                        help="display scale factor (0.2–1.0). Default 0.45 fits most screens")
    parser.add_argument("--max-width", type=int, default=1100,
                        help="max window width in pixels")
    parser.add_argument("--experiment", action="store_true",
                        help="run offline filter + threshold experiments then exit")
    parser.add_argument("--image", default="data/example_1.png",
                        help="image used for experiments")
    args = parser.parse_args()

    src = args.source
    if not (isinstance(src, int) or (isinstance(src, str) and src.isdigit())):
        p = Path(src)
        if not p.is_absolute() and not p.exists():
            alt = Path(__file__).resolve().parent.parent / src
            if alt.exists():
                src = str(alt)

    if args.experiment:
        img = args.image
        p = Path(img)
        if not p.exists():
            alt = Path(__file__).resolve().parent.parent / img
            if alt.exists():
                img = str(alt)
        print("Running filter experiment...")
        run_filter_experiment(img)
        print("\nRunning threshold experiment...")
        run_threshold_experiment(img)
        return

    if Path(src).is_file() and Path(src).suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
        print(f"[INFO] Single image detected → will loop it. Path: {src}")
        vs_test = None
        from tempfile import TemporaryDirectory
        import shutil
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / Path(src).name
            shutil.copy(src, dest)
            run_live(
                source=tmp,
                filter_name=args.filter,
                threshold_name=args.threshold,
                snapshot_dir=args.snapshots,
                mirror=args.mirror,
                scale=args.scale,
                max_width=args.max_width,
            )
        return

    run_live(
        source=src,
        filter_name=args.filter,
        threshold_name=args.threshold,
        snapshot_dir=args.snapshots,
        mirror=args.mirror,
        scale=args.scale,
        max_width=args.max_width,
    )


if __name__ == "__main__":
    main()
