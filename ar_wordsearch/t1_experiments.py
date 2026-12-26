from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .preprocess import (
    add_gaussian_noise,
    add_motion_blur,
    apply_bilateral,
    apply_gaussian,
    apply_median,
    preprocess_pipeline,
    psnr,
    threshold_adaptive,
    threshold_otsu,
)
from .t2.detector import run_t2
from .t3.recognize import LetterRecognizer, solve_grid
from .t4.lighting import adaptive_binarize, read_binarize

ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

FILTERS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "none": lambda g: g,
    "gaussian": apply_gaussian,
    "median": apply_median,
    "bilateral": apply_bilateral,
}

THRESHOLDS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "otsu": threshold_otsu,
    "adaptive": threshold_adaptive,
}


def load_truth(path: str | Path) -> List[str]:
    rows = [ln.strip().upper() for ln in Path(path).read_text().splitlines() if ln.strip()]
    if not rows or len({len(r) for r in rows}) != 1:
        raise ValueError(f"{path}: every row must have the same number of letters")
    return rows


def grid_accuracy(letters: Sequence[Sequence[str]], truth: Sequence[str]) -> Tuple[int, int, int]:
    got = np.array([list(r) for r in letters])
    ref = np.array([list(r) for r in truth])
    best = (0, int(ref.size), 0)
    for k in range(4):
        t = np.rot90(ref, k)
        if t.shape == got.shape:
            correct = int((t == got).sum())
            if correct > best[0]:
                best = (correct, int(t.size), 90 * k)
    return best


def add_salt_pepper(gray: np.ndarray, amount: float = 0.05,
                    rng: Optional[np.random.Generator] = None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    out = gray.copy()
    mask = rng.random(gray.shape)
    out[mask < amount / 2] = 0
    out[mask > 1 - amount / 2] = 255
    return out


def degradation_cases(gray: np.ndarray, seed: int = 0) -> Dict[str, np.ndarray]:
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    noisy = add_gaussian_noise(gray, sigma=25)
    return {
        "clean": gray,
        "gaussian_noise": noisy,
        "salt_pepper": add_salt_pepper(gray, 0.05, rng),
        "motion_blur": add_motion_blur(gray, size=15, angle=20),
        "noise+blur": add_motion_blur(noisy, size=11, angle=0),
    }


def illumination_cases(shape: Tuple[int, int]) -> Dict[str, np.ndarray]:
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gradient = np.tile(np.linspace(0.2, 1.0, w, dtype=np.float32), (h, 1))
    r = np.sqrt((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / np.sqrt((w / 2) ** 2 + (h / 2) ** 2)
    vignette = 1.0 - 0.8 * r ** 2
    shadow = np.where(xx + 0.6 * yy < 0.75 * w, 0.3, 1.0).astype(np.float32)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 6)
    return {
        "uniform": np.ones((h, w), np.float32),
        "gradient": gradient,
        "vignette": vignette.astype(np.float32),
        "hard_shadow": shadow,
    }


def apply_light(gray: np.ndarray, light: np.ndarray) -> np.ndarray:
    return np.clip(gray.astype(np.float32) * light, 0, 255).astype(np.uint8)


class Reference:
    def __init__(self, image_path: str | Path, truth_path: str | Path):
        self.image = cv2.imread(str(image_path))
        if self.image is None:
            raise FileNotFoundError(image_path)
        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        grid = run_t2(self.image, preprocess_pipeline(self.image))
        if not grid.grid_detected:
            raise RuntimeError(f"no grid detected on the reference image {image_path}")
        self.H = grid.homography_matrix
        self.rows, self.cols = grid.rows, grid.cols
        self.warp_h, self.warp_w = grid.rectified_grid.shape[:2]
        self.truth = load_truth(truth_path)
        self.recognizer = LetterRecognizer()

    def warp(self, img: np.ndarray, nearest: bool = False) -> np.ndarray:
        flag = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
        return cv2.warpPerspective(img, self.H, (self.warp_w, self.warp_h), flags=flag)

    def read_binary(self, rect_binary: np.ndarray) -> Tuple[float, int, int]:
        letters, _, _ = self.recognizer.read_grid(rect_binary, self.rows, self.cols)
        correct, total, _ = grid_accuracy(letters, self.truth)
        return correct / max(total, 1), correct, total


def _ms(fn: Callable[[], np.ndarray], repeats: int = 3) -> Tuple[np.ndarray, float]:
    best, out = float("inf"), None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, (time.perf_counter() - t0) * 1000.0)
    return out, best


def run_filters(ref: Reference) -> List[Dict]:
    rows: List[Dict] = []
    for case, degraded in degradation_cases(ref.gray).items():
        for name, fn in FILTERS.items():
            filtered, ms = _ms(lambda: fn(degraded))
            rect_bin = adaptive_binarize(ref.warp(filtered))
            acc, correct, total = ref.read_binary(rect_bin)
            rows.append({
                "case": case,
                "filter": name,
                "psnr_db": round(psnr(ref.gray, filtered), 2),
                "time_ms": round(ms, 2),
                "reading_accuracy": round(acc, 4),
                "correct": correct,
                "total": total,
            })
    return rows


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def run_thresholds(ref: Reference, panel_path: Optional[Path] = None) -> List[Dict]:
    clean_ink = threshold_adaptive(apply_median(ref.gray))
    rows: List[Dict] = []
    tiles: List[np.ndarray] = []
    for light_name, light in illumination_cases(ref.gray.shape).items():
        lit = apply_median(apply_light(ref.gray, light))
        row_tiles = [lit]
        for name, fn in THRESHOLDS.items():
            binary, ms = _ms(lambda: fn(lit))
            acc, correct, total = ref.read_binary(ref.warp(binary, nearest=True))
            rows.append({
                "lighting": light_name,
                "threshold": name,
                "reading_accuracy": round(acc, 4),
                "correct": correct,
                "total": total,
                "ink_iou_vs_clean": round(_iou(binary, clean_ink), 4),
                "time_ms": round(ms, 2),
            })
            row_tiles.append(255 - binary)
        tiles.append(np.hstack(row_tiles))

    if panel_path is not None:
        panel = cv2.cvtColor(np.vstack(tiles), cv2.COLOR_GRAY2BGR)
        h = ref.gray.shape[0]
        w = ref.gray.shape[1]
        for i, light_name in enumerate(illumination_cases(ref.gray.shape)):
            for j, label in enumerate(["input: " + light_name] + [
                    f"{r['threshold']}: {r['reading_accuracy']*100:.0f}% letters"
                    for r in rows if r["lighting"] == light_name]):
                cv2.putText(panel, label, (j * w + 20, i * h + 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4, cv2.LINE_AA)
        panel = cv2.resize(panel, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
        panel_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(panel_path), panel)
    return rows


def evaluate_snapshot(img: np.ndarray, truth: Sequence[str], words: Sequence[str],
                      recognizer: LetterRecognizer) -> Dict:
    t0 = time.perf_counter()
    grid = run_t2(img, preprocess_pipeline(img))
    row: Dict = {"detected": bool(grid.grid_detected), "grid": "none",
                 "size_ok": False, "reading_accuracy": 0.0, "correct": 0,
                 "total": len(truth) * len(truth[0]), "rotation": "",
                 "words_found": 0}
    if grid.grid_detected:
        res = solve_grid(read_binarize(grid.rectified_grid), grid.rows, grid.cols,
                         words, recognizer)
        correct, total, _ = grid_accuracy(res.letters, truth)
        expected = {(len(truth), len(truth[0])), (len(truth[0]), len(truth))}
        row.update({
            "grid": f"{grid.rows}x{grid.cols}",
            "size_ok": (grid.rows, grid.cols) in expected,
            "reading_accuracy": round(correct / max(total, 1), 4),
            "correct": correct,
            "total": total,
            "rotation": res.rotation,
            "words_found": len(res.word_matches),
        })
    row["time_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return row


def run_snapshots(folder: str | Path, truth_path: str | Path,
                  words: Sequence[str]) -> List[Dict]:
    truth = load_truth(truth_path)
    recognizer = LetterRecognizer()
    paths = sorted(p for p in Path(folder).iterdir()
                   if p.suffix.lower() in IMAGE_EXTS and not p.stem.endswith(("_bin", "_ar")))
    rows: List[Dict] = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        row = {"snapshot": p.name}
        row.update(evaluate_snapshot(img, truth, words, recognizer))
        rows.append(row)
    return rows


def write_rows(rows: List[Dict], csv_path: Path, summary: Optional[Dict] = None) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    payload = {"rows": rows}
    if summary:
        payload["summary"] = summary
    csv_path.with_suffix(".json").write_text(json.dumps(payload, indent=2))


def print_table(rows: List[Dict], title: str) -> None:
    if not rows:
        print(f"\n{title}: no rows")
        return
    keys = list(rows[0].keys())
    widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in keys}
    print(f"\n{title}")
    print("  ".join(k.ljust(widths[k]) for k in keys))
    for r in rows:
        print("  ".join(str(r[k]).ljust(widths[k]) for k in keys))


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.exists() or p.is_absolute() else ROOT / p


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="T1 measured experiments")
    ap.add_argument("experiment", choices=["filters", "thresholds", "snapshots", "all"])
    ap.add_argument("--image", default="data/example_1.png", help="clean reference image")
    ap.add_argument("--truth", default="data/example_1_grid.txt", help="ground-truth letter grid")
    ap.add_argument("--words", default="data/words.txt")
    ap.add_argument("--dir", default="snapshots_real", help="folder of real camera snapshots")
    ap.add_argument("--out", default="results")
    ap.add_argument("--panels", default="experiments")
    args = ap.parse_args(argv)

    out = _resolve(args.out)
    if args.experiment in ("filters", "thresholds", "all"):
        ref = Reference(_resolve(args.image), _resolve(args.truth))
        if args.experiment in ("filters", "all"):
            rows = run_filters(ref)
            write_rows(rows, out / "t1_filters.csv")
            print_table(rows, "T1 filters: PSNR, time and reading accuracy")
        if args.experiment in ("thresholds", "all"):
            rows = run_thresholds(ref, _resolve(args.panels) / "t1_threshold_lighting.png")
            write_rows(rows, out / "t1_thresholds.csv")
            print_table(rows, "T1 thresholds under uneven lighting")

    if args.experiment in ("snapshots", "all"):
        folder = _resolve(args.dir)
        if not folder.is_dir():
            print(f"\n[snapshots] folder {folder} not found - save real camera "
                  f"snapshots there (key 's' in the live window) and run again")
            return
        words_path = _resolve(args.words)
        words = [w.strip().upper() for w in words_path.read_text().splitlines() if w.strip()]
        rows = run_snapshots(folder, _resolve(args.truth), words)
        detected = [r for r in rows if r["detected"]]
        correct = sum(r["correct"] for r in rows)
        total = sum(r["total"] for r in rows)
        summary = {
            "snapshots": len(rows),
            "grid_detected": len(detected),
            "size_correct": sum(1 for r in rows if r["size_ok"]),
            "reading_accuracy_all": round(correct / max(total, 1), 4),
            "reading_accuracy_detected": round(
                sum(r["correct"] for r in detected) / max(sum(r["total"] for r in detected), 1), 4),
        }
        write_rows(rows, out / "t1_snapshots.csv", summary)
        print_table(rows, f"T1 snapshots in {folder}")
        print("summary:", summary)


if __name__ == "__main__":
    main()
