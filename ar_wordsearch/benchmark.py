from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

import cv2
import numpy as np

from .t5_pipeline import T5Pipeline, load_words


def _resize_cover(img: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(width / w, height / h)
    resized = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))),
                         interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), 20, np.uint8)
    h2, w2 = resized.shape[:2]
    y0, x0 = (height - h2) // 2, (width - w2) // 2
    canvas[y0:y0 + h2, x0:x0 + w2] = resized
    return canvas


def _moving_frame(base: np.ndarray, i: int, frames: int) -> np.ndarray:
    h, w = base.shape[:2]
    ang = 6.0 * np.sin(2 * np.pi * i / max(frames, 1))
    dx = 18.0 * np.sin(2 * np.pi * i / max(frames, 1) + 0.7)
    dy = 12.0 * np.cos(2 * np.pi * i / max(frames, 1))
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    M[0, 2] += dx
    M[1, 2] += dy
    return cv2.warpAffine(base, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def run_benchmark(source: str, words: Sequence[str], frames: int = 60,
                  width: int = 1280, height: int = 720,
                  snapshots: str | None = "snapshots_live",
                  out_dir: str = "results") -> Dict:
    src = Path(source)
    if not src.exists():
        alt = Path(__file__).resolve().parent.parent / source
        if alt.exists():
            src = alt
    img = cv2.imread(str(src))
    if img is None:
        raise FileNotFoundError(f"cannot read {source}")

    base = _resize_cover(img, width, height)
    pipe = T5Pipeline(words)
    times: List[float] = []
    states: Dict[str, int] = {}
    first_words: List[str] = []
    snaps = Path(snapshots) if snapshots else None
    if snaps is not None:
        snaps.mkdir(parents=True, exist_ok=True)
    snap_every = max(1, frames // 10)
    snap_idx = 0

    import time
    for i in range(frames):
        frame = _moving_frame(base, i, frames)
        t0 = time.perf_counter()
        annotated, info = pipe.step(frame)
        times.append(time.perf_counter() - t0)
        states[info["state"]] = states.get(info["state"], 0) + 1
        if info["drawn_words"] and not first_words:
            first_words = list(info["drawn_words"])
        if snaps is not None and i % snap_every == 0 and snap_idx < 10:
            cv2.imwrite(str(snaps / f"live_{snap_idx:02d}_orig.png"), frame)
            cv2.imwrite(str(snaps / f"live_{snap_idx:02d}_ar.png"), annotated)
            snap_idx += 1

    ms = np.array(times, np.float64) * 1000.0
    result = {
        "source": str(src),
        "resolution": f"{width}x{height}",
        "frames": frames,
        "fps_median": round(float(1000.0 / np.median(ms)), 2),
        "fps_mean": round(float(1000.0 / ms.mean()), 2),
        "ms_median": round(float(np.median(ms)), 2),
        "ms_p95": round(float(np.percentile(ms, 95)), 2),
        "detection_ratio": round(float(pipe.tracker.detection_ratio), 4),
        "reco_runs": pipe.reco_runs,
        "blur_skipped": pipe.tracker.blur_skipped,
        "states": states,
        "words": first_words,
        "snapshots": snap_idx,
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "t5_performance.json").write_text(json.dumps(result, indent=2))
    return result


def _skew(img: np.ndarray, deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    k = float(np.tan(np.deg2rad(deg)))
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = np.float32([[k * h / 2, 0], [w - 1 - k * h / 2, 0],
                      [w - 1, h - 1], [0, h - 1]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _detect(frame: np.ndarray):
    from .preprocess import preprocess_pipeline
    from .t2.detector import run_t2

    t1 = preprocess_pipeline(frame, filter_name="median", threshold_name="adaptive",
                             downscale=0.5)
    grid = run_t2(frame, t1)
    if not grid.grid_detected:
        return False, 0, 0, 0.0
    c = grid.grid_corners
    side = float(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]))
    return True, grid.rows, grid.cols, round(side / max(grid.cols, 1), 1)


def run_limits(source: str, scales: Sequence[float] = (1.0, 0.8, 0.65, 0.5, 0.4, 0.33, 0.27),
               skews: Sequence[float] = (0, 10, 20, 30, 40, 50, 60),
               out_dir: str = "results") -> Dict:
    src = Path(source)
    if not src.exists():
        alt = Path(__file__).resolve().parent.parent / source
        if alt.exists():
            src = alt
    img = cv2.imread(str(src))
    if img is None:
        raise FileNotFoundError(f"cannot read {source}")

    size_rows = []
    smallest_cell = None
    for s in scales:
        frame = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ok, rows, cols, cell_px = _detect(frame)
        size_rows.append({"scale": s, "width": int(frame.shape[1]),
                          "detected": bool(ok), "rows": rows, "cols": cols,
                          "cell_px": cell_px})
        if ok and cell_px > 0:
            smallest_cell = cell_px if smallest_cell is None else min(smallest_cell, cell_px)

    skew_rows = []
    largest_skew = None
    for deg in skews:
        frame = _skew(img, deg)
        ok, rows, cols, cell_px = _detect(frame)
        skew_rows.append({"skew_deg": deg, "detected": bool(ok),
                          "rows": rows, "cols": cols, "cell_px": cell_px})
        if ok:
            largest_skew = deg

    result = {
        "source": str(src),
        "smallest_detected_cell_px": smallest_cell,
        "largest_detected_skew_deg": largest_skew,
        "cell_sizes": size_rows,
        "skews": skew_rows,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "t2_limits.json").write_text(json.dumps(result, indent=2))
    return result


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="T1->T5 performance benchmark")
    p.add_argument("--source", default="data/example_1.png")
    p.add_argument("--words", default="data/words.txt")
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--snapshots", default="snapshots_live")
    p.add_argument("--out", default="results")
    p.add_argument("--limits", action="store_true",
                   help="also sweep the smallest cell size and largest skew")
    args = p.parse_args(argv)

    words = load_words(args.words)
    result = run_benchmark(args.source, words, frames=args.frames,
                           width=args.width, height=args.height,
                           snapshots=args.snapshots, out_dir=args.out)
    print("[T5 BENCHMARK]")
    for k, v in result.items():
        print(f"  {k}: {v}")
    print(f"[T5] wrote {Path(args.out) / 't5_performance.json'}")

    if args.limits:
        limits = run_limits(args.source, out_dir=args.out)
        print("[T2 LIMITS]")
        print(f"  smallest detected cell: {limits['smallest_detected_cell_px']} px")
        print(f"  largest detected skew : {limits['largest_detected_skew_deg']} deg")
        print(f"[T2] wrote {Path(args.out) / 't2_limits.json'}")


if __name__ == "__main__":
    main()
