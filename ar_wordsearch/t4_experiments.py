from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .preprocess import preprocess_pipeline
from .t1_experiments import grid_accuracy, load_truth
from .t2.detector import run_t2
from .t3.recognize import LetterRecognizer, solve_grid
from .t4.lighting import read_binarize
from .t4.tracker import TrackingState
from .t5_pipeline import T5Pipeline, load_words

ROOT = Path(__file__).resolve().parent.parent
W, H = 1280, 720
FOCAL = 1000.0
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def table_background(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bg = cv2.GaussianBlur(rng.integers(60, 140, (H, W, 3), dtype=np.uint8), (0, 0), 3)
    return (bg * np.array([0.55, 0.75, 1.0])).astype(np.uint8)


class Page:

    def __init__(self, image: np.ndarray, grid_corners: np.ndarray,
                 letters: Sequence[str], words: Sequence[str]):
        self.image = image
        self.grid = np.asarray(grid_corners, np.float32).reshape(4, 2)
        self.letters = [str(r) for r in letters]
        self.rows, self.cols = len(self.letters), len(self.letters[0])
        self.words = list(words)

    @property
    def size(self) -> Tuple[int, int]:
        h, w = self.image.shape[:2]
        return w, h

    def cell_centres(self) -> np.ndarray:
        src = np.float32([[0, 0], [self.cols, 0], [self.cols, self.rows], [0, self.rows]])
        Hg = cv2.getPerspectiveTransform(src, self.grid)
        pts = np.float32([[c + 0.5, r + 0.5] for r in range(self.rows)
                          for c in range(self.cols)]).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, Hg).reshape(-1, 2)


def example_page() -> Page:
    img = cv2.imread(str(ROOT / "data" / "example_1.png"))
    grid = run_t2(img, preprocess_pipeline(img))
    truth = load_truth(ROOT / "data" / "example_1_grid.txt")
    return Page(img, grid.grid_corners, truth, load_words(ROOT / "data" / "words.txt"))


def swapped_page(page: Page, seed: int = 4) -> Page:
    rng = np.random.default_rng(seed)
    rows, cols = page.rows, page.cols
    grid = [[ALPHABET[i] for i in rng.integers(0, 26, cols)] for _ in range(rows)]
    for r, c, dr, dc, word in ((1, 2, 0, 1, "ROBOT"), (3, 8, 1, 0, "EDGE"),
                               (9, 9, -1, -1, "CAMERA")):
        for k, ch in enumerate(word):
            grid[r + dr * k][c + dc * k] = ch
    img = page.image.copy()
    src = np.float32([[0, 0], [cols, 0], [cols, rows], [0, rows]])
    Hg = cv2.getPerspectiveTransform(src, page.grid)
    cell = float(np.linalg.norm(page.grid[1] - page.grid[0])) / cols
    for r in range(rows):
        for c in range(cols):
            quad = cv2.perspectiveTransform(
                np.float32([[c + .12, r + .12], [c + .88, r + .12], [c + .88, r + .88],
                            [c + .12, r + .88]]).reshape(-1, 1, 2), Hg).reshape(-1, 2)
            cv2.fillConvexPoly(img, quad.astype(np.int32), (255, 255, 255))
            ch = grid[r][c]
            scale = cell / 48.0
            (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_DUPLEX, scale, 2)
            cx, cy = cv2.perspectiveTransform(np.float32([[[c + .5, r + .5]]]), Hg)[0, 0]
            cv2.putText(img, ch, (int(cx - tw / 2), int(cy + th / 2)), cv2.FONT_HERSHEY_DUPLEX,
                        scale, (40, 40, 40), 2, cv2.LINE_AA)
    return Page(img, page.grid, ["".join(r) for r in grid], page.words)


def camera_homography(page: Page, tilt_x: float = 0.0, tilt_y: float = 0.0,
                      roll: float = 0.0, height_frac: float = 0.9,
                      shift: Tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    pw, ph = page.size
    scale = height_frac * H / ph
    X = (np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]) - [pw / 2, ph / 2]) * scale
    P = np.hstack([X, np.zeros((4, 1), np.float32)])
    ax, ay, az = np.deg2rad([tilt_x, tilt_y, roll])
    Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    P = P @ (Rx @ Ry @ Rz).T
    P[:, 2] += FOCAL
    uv = FOCAL * P[:, :2] / P[:, 2:3] + [W / 2 + shift[0], H / 2 + shift[1]]
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    return cv2.getPerspectiveTransform(src, uv.astype(np.float32))


def render(page: Page, M: np.ndarray, bg: np.ndarray, rng: np.random.Generator,
           blur: float = 0.7, noise: float = 4.0) -> np.ndarray:
    frame = cv2.warpPerspective(page.image, M, (W, H), dst=bg.copy(),
                                borderMode=cv2.BORDER_TRANSPARENT, flags=cv2.INTER_AREA)
    if blur > 0:
        frame = cv2.GaussianBlur(frame, (0, 0), blur)
    if noise > 0:
        frame = np.clip(frame + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
    return frame


def project(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(pts, np.float32).reshape(-1, 1, 2), M).reshape(-1, 2)


def hand_pose(i: int) -> Tuple[float, float]:
    return 30.0 * np.sin(i / 4.0), 20.0 * np.cos(i / 6.0)


def add_hand(frame: np.ndarray, grid_px: np.ndarray, depth: float, i: int,
             rng: np.random.Generator) -> np.ndarray:
    mask = np.zeros((H, W), np.uint8)
    if depth <= 0:
        return mask
    x_min, x_max = grid_px[:, 0].min(), grid_px[:, 0].max()
    y_min, y_max = grid_px[:, 1].min(), grid_px[:, 1].max()
    dx, dy = hand_pose(i)
    tip = x_max - depth * (x_max - x_min) + dx
    cy = (y_min + y_max) / 2 + dy
    half = 0.32 * (y_max - y_min)
    cv2.ellipse(mask, (int(tip + half), int(cy)), (int(half), int(half)), 0, 0, 360, 255, -1)
    cv2.rectangle(mask, (int(tip + half), int(cy - half)), (W, int(cy + half)), 255, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 2)
    shade = np.linspace(0.85, 1.05, W, dtype=np.float32)[None, :, None]
    skin = np.full((H, W, 3), (105, 145, 200), np.float32) * shade
    skin += rng.normal(0, 6, (H, W, 1))
    a = (mask / 255.0)[..., None]
    frame[:] = np.clip(frame * (1 - a) + skin * a, 0, 255).astype(np.uint8)
    return mask


def moving_pose(page: Page, i: int, amp: float = 1.0) -> np.ndarray:
    return camera_homography(page, tilt_x=8 * np.sin(i / 17) * amp,
                             tilt_y=6 * np.sin(i / 13 + 1) * amp, roll=5 * np.sin(i / 15) * amp,
                             shift=(25 * np.sin(i / 11) * amp, 15 * np.cos(i / 13) * amp))


def _corner_error(a: Optional[np.ndarray], b: np.ndarray) -> float:
    if a is None:
        return float("nan")
    return float(np.max(np.linalg.norm(np.asarray(a) - b, axis=1)))


def run_occlusion(page: Page, depths: Sequence[float] = (0, 0.1, 0.2, 0.3, 0.35, 0.45, 0.6),
                  frames: int = 90, enter: int = 30, snapshots: Optional[Path] = None) -> List[Dict]:
    rows_out = []
    bg = table_background()
    centres = page.cell_centres()
    for depth in depths:
        rng = np.random.default_rng(0)
        pipe = T5Pipeline(page.words)
        key = None
        drift, covered, reliable, states = [], [], 0, {}
        snap = None
        for i in range(frames):
            M = moving_pose(page, i)
            frame = render(page, M, bg, rng)
            d = depth if i >= enter else 0.0
            mask = add_hand(frame, project(M, page.grid), d, i, rng)
            ann, info = pipe.step(frame)
            tr = pipe.tracker
            if key is None and tr.state in (TrackingState.READ, TrackingState.TRACK):
                key = (M.copy(), tr.raw_corners.copy())
            if i < enter:
                continue
            c = project(M, centres)
            inside = [(0 <= x < W and 0 <= y < H and mask[int(y), int(x)] > 127) for x, y in c]
            covered.append(float(np.mean(inside)))
            states[info["state"]] = states.get(info["state"], 0) + 1
            if info["reliable"]:
                reliable += 1
                if key is not None:
                    gt = project(M @ np.linalg.inv(key[0]), key[1])
                    drift.append(_corner_error(tr.raw_corners, gt))
            if snap is None and i >= enter + 20:
                snap = ann
        n = frames - enter
        rows_out.append({
            "hand_depth": depth,
            "cells_covered_mean": round(float(np.mean(covered)), 3),
            "cells_covered_max": round(float(np.max(covered)), 3),
            "tracked_share": round(reliable / n, 3),
            "states": states,
            "drift_median_px": round(float(np.median(drift)), 2) if drift else None,
            "drift_max_px": round(float(np.max(drift)), 2) if drift else None,
            "detection_ratio": round(float(pipe.tracker.detection_ratio), 3),
            "words_shown": len(info["drawn_words"]),
        })
        if snapshots is not None and snap is not None:
            snapshots.mkdir(parents=True, exist_ok=True)
            pct = int(round(100 * np.mean(covered)))
            cv2.imwrite(str(snapshots / f"t4_occlusion_{pct:02d}pct.jpg"),
                        cv2.resize(snap, None, fx=0.5, fy=0.5))
    return rows_out


def read_frame(frame: np.ndarray, page: Page, rec: LetterRecognizer) -> Dict:
    grid = run_t2(frame, preprocess_pipeline(frame))
    if not grid.grid_detected:
        return {"detected": False, "size_ok": False, "accuracy": 0.0, "words": 0}
    size_ok = (grid.rows, grid.cols) in ((page.rows, page.cols), (page.cols, page.rows))
    if not size_ok:
        return {"detected": True, "size_ok": False, "accuracy": 0.0, "words": 0}
    res = solve_grid(read_binarize(grid.rectified_grid), grid.rows, grid.cols, page.words, rec)
    ok, total, _ = grid_accuracy(res.letters, page.letters)
    hidden = [w for w in page.words if w != "ROBOT"]
    found = [w for w in res.words() if w in hidden]
    return {"detected": True, "size_ok": True, "accuracy": round(ok / max(total, 1), 4),
            "words": len(found), "false_words": [w for w in res.words() if w not in hidden]}


def reading_ok(r: Dict, n_words: int) -> bool:
    return r["size_ok"] and r["accuracy"] >= 0.95 and r["words"] == n_words


def run_limits(page: Page) -> Dict:
    rec = LetterRecognizer()
    rng = np.random.default_rng(0)
    bg = table_background()
    n_words = len([w for w in page.words if w != "ROBOT"])
    pw, ph = page.size
    grid_w_page = float(np.linalg.norm(page.grid[1] - page.grid[0]))

    def cell_px(M):
        g = project(M, page.grid)
        side = np.mean([np.linalg.norm(g[k] - g[(k + 1) % 4]) for k in range(4)])
        return float(side / page.cols)

    sizes = []
    for frac in (0.95, 0.8, 0.65, 0.55, 0.45, 0.4, 0.35, 0.3, 0.27, 0.24, 0.21, 0.18):
        M = camera_homography(page, height_frac=frac)
        r = read_frame(render(page, M, bg, rng), page, rec)
        sizes.append({"page_height_frac": frac, "cell_px": round(cell_px(M), 1), **r,
                      "reading_ok": reading_ok(r, n_words)})
    tilts = []
    for axis in ("x", "y"):
        for deg in range(0, 80, 5):
            M = camera_homography(page, **{f"tilt_{axis}": float(deg)}, height_frac=0.8)
            r = read_frame(render(page, M, bg, rng), page, rec)
            tilts.append({"axis": axis, "tilt_deg": deg, "cell_px_min": round(_min_cell(M, page), 1),
                          **r, "reading_ok": reading_ok(r, n_words)})
    rotations = []
    for deg in range(0, 360, 15):
        M = camera_homography(page, roll=float(deg), height_frac=0.6)
        r = read_frame(render(page, M, bg, rng), page, rec)
        rotations.append({"roll_deg": deg, **r, "reading_ok": reading_ok(r, n_words)})

    def first_fail(rows, key):
        last = None
        for row in rows:
            if not row["reading_ok"]:
                break
            last = row[key]
        return last

    real = real_photo_points(rec)
    result = {
        "criterion": "right grid size, >= 95% letters correct and all hidden words found",
        "smallest_cell_px": first_fail(sizes, "cell_px"),
        "largest_tilt_deg": {ax: first_fail([t for t in tilts if t["axis"] == ax], "tilt_deg")
                             for ax in ("x", "y")},
        "rotations_ok": sum(r["reading_ok"] for r in rotations),
        "rotations_total": len(rotations),
        "cell_sizes": sizes, "tilts": tilts, "rotations": rotations,
        "real_photos": real,
    }
    del grid_w_page, pw, ph
    return result


def _min_cell(M: np.ndarray, page: Page) -> float:
    g = project(M, page.grid)
    sides = [np.linalg.norm(g[k] - g[(k + 1) % 4]) for k in range(4)]
    return float(min(sides) / page.cols)


def real_photo_points(rec: LetterRecognizer) -> List[Dict]:
    truth = load_truth(ROOT / "data" / "example_1_grid.txt")
    words = [w for w in load_words(ROOT / "data" / "words.txt")]
    out = []
    for name in ("example_1.png", "distance1.jpg", "image_14c161d7.jpg", "image_1e569403.jpg",
                 "image_9e3ec1bf.jpg", "maeel.jpg", "on_table.jpg", "user_angle.jpg"):
        img = cv2.imread(str(ROOT / "data" / name))
        grid = run_t2(img, preprocess_pipeline(img))
        if not grid.grid_detected:
            out.append({"photo": name, "detected": False})
            continue
        c = grid.grid_corners
        sides = [float(np.linalg.norm(c[k] - c[(k + 1) % 4])) for k in range(4)]
        res = solve_grid(read_binarize(grid.rectified_grid), grid.rows, grid.cols, words, rec)
        ok, total, _ = grid_accuracy(res.letters, truth)
        out.append({"photo": name, "detected": True, "grid": f"{grid.rows}x{grid.cols}",
                    "cell_px_min": round(min(sides) / grid.cols, 1),
                    "cell_px_mean": round(float(np.mean(sides)) / grid.cols, 1),
                    "side_ratio": round(min(sides) / max(sides), 2),
                    "accuracy": round(ok / max(total, 1), 3),
                    "words": len([w for w in res.words() if w != "ROBOT"])})
    return out


def run_swap(page: Page, frames: int = 120, swap_at: int = 45, gap: int = 15,
             snapshots: Optional[Path] = None,
             modes: Sequence[str] = ("in_place", "removed", "same_page_back")) -> List[Dict]:
    other = swapped_page(page)
    out = []
    bg = table_background()
    for mode in modes:
        rng = np.random.default_rng(0)
        pipe = T5Pipeline(page.words)
        before, after_frame, stale = None, None, 0
        expected_new = ({w for w in page.words if w != "ROBOT"} if mode == "same_page_back"
                        else {"ROBOT", "EDGE", "CAMERA"})
        for i in range(frames):
            M = moving_pose(page, i, amp=0.5)
            if mode != "in_place" and swap_at <= i < swap_at + gap:
                frame = bg.copy()
            elif mode == "same_page_back":
                frame = render(page, M, bg, rng)
            else:
                frame = render(other if i >= swap_at else page, M, bg, rng)
            ann, info = pipe.step(frame)
            shown = set(info["drawn_words"])
            back = swap_at if mode == "in_place" else swap_at + gap
            if i == swap_at - 1:
                before = sorted(shown)
            if i >= swap_at and shown and (i < back or not shown <= expected_new):
                stale += 1
            if i >= back and after_frame is None and shown and shown <= expected_new:
                after_frame = i
                if snapshots is not None:
                    snapshots.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(snapshots / f"t4_swap_{mode}.jpg"),
                                cv2.resize(ann, None, fx=0.5, fy=0.5))
        final = sorted(set(info["drawn_words"]))
        out.append({"mode": mode, "words_before": before, "words_after": final,
                    "expected_after": sorted(expected_new),
                    "new_page_correct": set(final) == expected_new,
                    "frames_until_words_shown": (after_frame - back) if after_frame else None,
                    "frames_with_wrong_overlay": stale,
                    "swaps_detected_by_content_check": pipe.swaps,
                    "word_searches": pipe.search_runs, "readings_reused": pipe.search_reused})
    return out


def motion_blur(frame: np.ndarray, length: int = 25, angle: float = 0.0) -> np.ndarray:
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D((length / 2 - .5, length / 2 - .5), angle, 1.0),
                       (length, length))
    return cv2.filter2D(frame, -1, k / k.sum())


def shadow(frame: np.ndarray, i: int) -> np.ndarray:
    x = np.arange(W, dtype=np.float32)
    grad = 0.55 + 0.45 * x / W
    centre = (i * 18) % (W + 400) - 200
    band = 1.0 - 0.55 * np.exp(-((x - centre) / 110.0) ** 2)
    light = (grad * band)[None, :, None]
    return np.clip(frame * light, 0, 255).astype(np.uint8)


def run_stability(page: Page) -> Dict:
    bg = table_background()
    res: Dict = {}

    rng = np.random.default_rng(0)
    pipe = T5Pipeline(page.words)
    M = camera_homography(page, tilt_x=10, height_frac=0.85)
    for _ in range(150):
        pipe.step(render(page, M, bg, rng))
    res["still"] = {"frames": 150, "detection_ratio": round(pipe.tracker.detection_ratio, 3),
                    "reads": pipe.reco_runs, "word_searches": pipe.search_runs}

    rng = np.random.default_rng(0)
    pipe = T5Pipeline(page.words)
    blurred_reads = 0
    reads_before = 0
    reliable = 0
    for i in range(150):
        frame = render(page, moving_pose(page, i), bg, rng)
        blur = 3 <= i % 40 <= 8
        if blur:
            frame = motion_blur(frame, 25, angle=20.0 * (i % 3))
        _, info = pipe.step(frame)
        if blur and pipe.reco_runs > reads_before:
            blurred_reads += 1
        reads_before = pipe.reco_runs
        reliable += int(info["reliable"])
    res["moving_with_blur"] = {
        "frames": 150, "detection_ratio": round(pipe.tracker.detection_ratio, 3),
        "blurred_frames": int(sum(3 <= i % 40 <= 8 for i in range(150))),
        "blur_frames_skipped": pipe.tracker.blur_skipped,
        "reads_on_blurred_frames": blurred_reads,
        "tracked_share": round(reliable / 150, 3),
        "reads": pipe.reco_runs, "word_searches": pipe.search_runs,
        "refresh_detections": pipe.tracker.refreshes, "reanchors": pipe.tracker.reanchors,
        "words": sorted(info["drawn_words"])}

    rng = np.random.default_rng(0)
    pipe = T5Pipeline(page.words)
    reliable = 0
    for i in range(150):
        frame = shadow(render(page, moving_pose(page, i), bg, rng), i)
        _, info = pipe.step(frame)
        reliable += int(info["reliable"])
    res["shadow_and_uneven_light"] = {
        "frames": 150, "tracked_share": round(reliable / 150, 3),
        "detection_ratio": round(pipe.tracker.detection_ratio, 3),
        "words": sorted(info["drawn_words"])}
    return res


def _write(out: Path, name: str, data, rows: Optional[List[Dict]] = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(data, indent=2, default=str))
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                            for k, v in r.items()})


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="T4 robustness experiments")
    p.add_argument("what", choices=["occlusion", "limits", "swap", "stability", "all"])
    p.add_argument("--out", default="results")
    p.add_argument("--snapshots", default="experiments")
    args = p.parse_args(argv)
    out, snaps = Path(args.out), Path(args.snapshots)
    page = example_page()

    if args.what in ("occlusion", "all"):
        rows = run_occlusion(page, snapshots=snaps)
        _write(out, "t4_occlusion", rows, rows)
        print("[T4] occlusion (hand over the moving page):")
        for r in rows:
            print(f"  cells covered {r['cells_covered_mean']*100:4.0f}% (max {r['cells_covered_max']*100:3.0f}%)"
                  f"  tracked {r['tracked_share']*100:5.1f}% of frames  drift median "
                  f"{r['drift_median_px']} px, max {r['drift_max_px']} px  words {r['words_shown']}")
    if args.what in ("limits", "all"):
        lim = run_limits(page)
        _write(out, "t4_limits", lim, lim["cell_sizes"] + lim["tilts"] + lim["rotations"])
        print(f"[T4] smallest cell read correctly: {lim['smallest_cell_px']} px")
        print(f"[T4] largest tilt read correctly: {lim['largest_tilt_deg']} deg")
        print(f"[T4] in-plane rotations read correctly: {lim['rotations_ok']}/{lim['rotations_total']}")
        for r in lim["real_photos"]:
            print("  photo", r)
    if args.what in ("swap", "all"):
        rows = run_swap(page, snapshots=snaps)
        _write(out, "t4_swap", rows, rows)
        for r in rows:
            print("[T4] swap", r)
    if args.what in ("stability", "all"):
        st = run_stability(page)
        _write(out, "t4_stability", st)
        for k, v in st.items():
            print(f"[T4] {k}: {v}")


if __name__ == "__main__":
    main()
