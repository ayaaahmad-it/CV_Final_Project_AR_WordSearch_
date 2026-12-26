from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from .t4_experiments import (H, W, add_hand, camera_homography, example_page, moving_pose,
                             project, render, shadow, table_background)
from .t5.overlay import STATUS_BAR_H
from .t5_pipeline import T5Pipeline


def _corner_err(pipe: T5Pipeline, M: np.ndarray, page) -> Optional[float]:
    tr = pipe.tracker
    if not tr.is_reliable or pipe.warp_w == 0:
        return None
    _, H_inv = tr.homography(pipe.warp_w, pipe.warp_h)
    if H_inv is None:
        return None
    w, h = pipe.warp_w - 1, pipe.warp_h - 1
    proj = project(H_inv, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return float(np.max(np.linalg.norm(proj - project(M, page.grid), axis=1)))


def _stats(errs: List[float]) -> Dict:
    if not errs:
        return {"frames": 0}
    e = np.array(errs)
    return {"frames": len(e), "median_px": round(float(np.median(e)), 2),
            "p95_px": round(float(np.percentile(e, 95)), 2), "max_px": round(float(e.max()), 2)}


def run_accuracy(page, frames: int = 150) -> Dict:
    bg = table_background()
    out: Dict = {}
    scenes = {
        "still": lambda i: camera_homography(page, tilt_x=10, height_frac=0.85),
        "moving": lambda i: moving_pose(page, i),
    }
    for name, pose in scenes.items():
        rng = np.random.default_rng(0)
        pipe = T5Pipeline(page.words)
        errs = []
        for i in range(frames):
            M = pose(i)
            pipe.step(render(page, M, bg, rng))
            e = _corner_err(pipe, M, page)
            if e is not None:
                errs.append(e)
        out[name] = {**_stats(errs), "live_check_median_px": (
            round(float(np.median(pipe.corner_errors)), 2) if pipe.corner_errors else None),
            "live_checks": len(pipe.corner_errors)}

    rng = np.random.default_rng(0)
    pipe = T5Pipeline(page.words)
    errs = []
    for i in range(frames):
        M = moving_pose(page, i)
        frame = render(page, M, bg, rng)
        if i >= 30:
            add_hand(frame, project(M, page.grid), 0.45, i, rng)
        pipe.step(frame)
        e = _corner_err(pipe, M, page)
        if e is not None and i >= 30:
            errs.append(e)
    out["moving_with_hand_24pct"] = _stats(errs)

    tilts = []
    for deg in (0, 10, 20, 30, 40, 50):
        rng = np.random.default_rng(0)
        pipe = T5Pipeline(page.words)
        errs = []
        for i in range(40):
            M = camera_homography(page, tilt_x=float(deg), roll=float(deg) / 2, height_frac=0.85)
            pipe.step(render(page, M, bg, rng))
            e = _corner_err(pipe, M, page)
            if e is not None:
                errs.append(e)
        tilts.append({"tilt_deg": deg, **_stats(errs)})
    out["tilts"] = tilts
    return out


def run_occlusion(page, depths: Sequence[float] = (0.2, 0.45), frames: int = 70,
                  enter: int = 25, snapshots: Optional[Path] = None) -> List[Dict]:
    bg = table_background()
    rows = []
    for depth in depths:
        for masked in (False, True):
            rng = np.random.default_rng(0)
            pipe = T5Pipeline(page.words, hide_occluded=masked)
            on_hand = painted = kept = visible_line = 0
            snap = None
            for i in range(frames):
                M = moving_pose(page, i)
                clean = render(page, M, bg, rng)
                frame = clean.copy()
                hand = add_hand(frame, project(M, page.grid), depth if i >= enter else 0.0,
                                i, rng) if i >= enter else np.zeros((H, W), np.uint8)
                ann, info = pipe.step(frame)
                if i < enter or not info["reliable"]:
                    continue
                diff = np.abs(ann.astype(np.int16) - frame.astype(np.int16)).max(axis=2) > 12
                diff[:STATUS_BAR_H + 4] = False
                on = hand > 127
                on_hand += int(np.count_nonzero(diff & on))
                painted += int(np.count_nonzero(diff))
                if masked:
                    ref, _ = _render_clean(pipe, clean)
                    line = (np.abs(ref.astype(np.int16) - clean.astype(np.int16)).max(axis=2) > 12)
                    line[:STATUS_BAR_H + 4] = False
                    line &= ~on
                    visible_line += int(np.count_nonzero(line))
                    kept += int(np.count_nonzero(diff & line))
                if snap is None and i >= enter + 15:
                    snap = ann
            rows.append({"hand_depth": depth, "occlusion_mask": masked,
                         "line_pixels_on_hand_pct": round(100.0 * on_hand / max(painted, 1), 2),
                         "visible_line_kept_pct": (round(100.0 * kept / max(visible_line, 1), 1)
                                                   if masked else None)})
            if snapshots is not None and snap is not None:
                snapshots.mkdir(parents=True, exist_ok=True)
                tag = "masked" if masked else "unmasked"
                cv2.imwrite(str(snapshots / f"t5_hand_{int(depth*100)}_{tag}.jpg"),
                            cv2.resize(snap, None, fx=0.5, fy=0.5))

    rng = np.random.default_rng(0)
    pipe = T5Pipeline(page.words)
    covered, words = [], []
    for i in range(150):
        _, info = pipe.step(shadow(render(page, moving_pose(page, i), bg, rng), i))
        if info["reliable"]:
            covered.append(info["covered_share"])
            words.append(len(info["drawn_words"]))
    rows.append({"scene": "moving shadow, no hand",
                 "covered_share_mean_pct": round(100 * float(np.mean(covered)), 2),
                 "covered_share_max_pct": round(100 * float(np.max(covered)), 2),
                 "words_drawn_min": int(min(words))})
    return rows


def _render_clean(pipe: T5Pipeline, clean: np.ndarray):
    from .t5.overlay import render as draw
    return draw(clean, pipe.tracker, pipe.recognition, pipe.warp_w, pipe.warp_h,
                layer=pipe.layer, occlusion=None)


def run_canvas(page, frames: int = 150) -> Dict:
    bg = table_background()
    rng = np.random.default_rng(0)
    pipe = T5Pipeline(page.words)
    drawn = 0
    for i in range(frames):
        _, info = pipe.step(render(page, moving_pose(page, i), bg, rng))
        drawn += int(bool(info["drawn_words"]))
    return {"frames": frames, "frames_with_lines": drawn, "canvas_rebuilds": pipe.layer.rebuilds,
            "word_searches": pipe.search_runs}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="T5 AR projection experiments")
    p.add_argument("what", choices=["accuracy", "occlusion", "canvas", "all"])
    p.add_argument("--out", default="results")
    p.add_argument("--snapshots", default="experiments")
    args = p.parse_args(argv)
    out, snaps = Path(args.out), Path(args.snapshots)
    out.mkdir(parents=True, exist_ok=True)
    page = example_page()
    res: Dict = {}
    if args.what in ("accuracy", "all"):
        res["accuracy"] = run_accuracy(page)
        for k, v in res["accuracy"].items():
            print(f"[T5] corner reprojection error, {k}: {v}")
    if args.what in ("occlusion", "all"):
        res["occlusion"] = run_occlusion(page, snapshots=snaps)
        for r in res["occlusion"]:
            print("[T5] occlusion", r)
    if args.what in ("canvas", "all"):
        res["canvas"] = run_canvas(page)
        print("[T5] canvas", res["canvas"])
    path = out / ("t5_projection.json" if args.what == "all" else f"t5_{args.what}.json")
    path.write_text(json.dumps(res, indent=2))
    print(f"[T5] wrote {path}")


if __name__ == "__main__":
    main()
