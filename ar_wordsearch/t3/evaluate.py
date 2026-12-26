from __future__ import annotations

import argparse
import csv
import json
import string
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from .features import CONFUSABLE_PAIRS
from .recognize import LetterRecognizer

ALPHABET = string.ascii_uppercase

HELD_OUT_FONTS: Tuple[int, ...] = (
    cv2.FONT_HERSHEY_COMPLEX_SMALL,
    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
    cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
    cv2.FONT_HERSHEY_SIMPLEX | cv2.FONT_ITALIC,
)


def render_grid(letters: Sequence[Sequence[str]], cell: int = 48,
                font: int = cv2.FONT_HERSHEY_COMPLEX_SMALL,
                scale: float = 1.2, thickness: int = 2) -> np.ndarray:
    rows, cols = len(letters), len(letters[0])
    img = np.zeros((rows * cell, cols * cell), np.uint8)
    for r in range(rows):
        for c in range(cols):
            ch = letters[r][c]
            (tw, th), _ = cv2.getTextSize(ch, font, scale, thickness)
            x = c * cell + (cell - tw) // 2
            y = r * cell + (cell + th) // 2
            cv2.putText(img, ch, (x, y), font, scale, 255, thickness, cv2.LINE_AA)
    return img


def make_dataset(grids: int = 10, size: int = 8, seed: int = 0,
                 cell: int = 36, scale: float = 0.95, thickness: int = 1,
                 noise: float = 10.0, blur: int = 5
                 ) -> List[Tuple[List[List[str]], np.ndarray, int]]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(grids):
        letters = [[ALPHABET[int(rng.integers(0, 26))] for _ in range(size)]
                   for _ in range(size)]
        font = HELD_OUT_FONTS[i % len(HELD_OUT_FONTS)]
        img = render_grid(letters, cell=cell, font=font, scale=scale, thickness=thickness)
        noisy = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255)
        noisy = cv2.GaussianBlur(noisy.astype(np.uint8), (blur, blur), 0)
        _, binary = cv2.threshold(noisy, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        out.append((letters, binary, font))
    return out


def evaluate(recognizer: LetterRecognizer, dataset, max_substitutions: int = 0) -> Dict:
    matrix = np.zeros((27, 27), np.int32)
    idx = {ch: i for i, ch in enumerate(ALPHABET)}
    idx["?"] = 26
    correct = top3_hits = total = 0

    for letters, binary, _font in dataset:
        rows, cols = len(letters), len(letters[0])
        pred, _conf, cands = recognizer.read_grid(binary, rows, cols)
        for r in range(rows):
            for c in range(cols):
                truth = letters[r][c]
                got = pred[r][c]
                matrix[idx[truth], idx.get(got, 26)] += 1
                total += 1
                correct += int(got == truth)
                top3 = [ch for ch, _ in cands[r][c][:3]]
                top3_hits += int(truth in top3)

    pairs = []
    for i, t in enumerate(ALPHABET):
        for j, p in enumerate(ALPHABET):
            if i != j and matrix[i, j] > 0:
                pairs.append({"true": t, "pred": p, "count": int(matrix[i, j])})
    pairs.sort(key=lambda d: d["count"], reverse=True)

    confusable = []
    for a, b in CONFUSABLE_PAIRS:
        n = int(matrix[idx[a], idx[b]] + matrix[idx[b], idx[a]])
        if n:
            confusable.append({"pair": f"{a}/{b}", "errors": n})

    return {
        "grids": len(dataset),
        "cells": total,
        "accuracy": correct / max(total, 1),
        "top3_accuracy": top3_hits / max(total, 1),
        "matrix": matrix.tolist(),
        "alphabet": ALPHABET + "?",
        "top_confusions": pairs[:10],
        "confusable_pairs": confusable,
    }


ROOT = Path(__file__).resolve().parents[2]

PHOTO_TRUTH = "data/example_1_grid.txt"
PHOTO_SET: Tuple[str, ...] = (
    "data/example_1.png", "data/distance1.jpg", "data/image_14c161d7.jpg",
    "data/image_1e569403.jpg", "data/image_9e3ec1bf.jpg", "data/maeel.jpg",
    "data/on_table.jpg", "data/user_angle.jpg",
)


def _empty_matrix() -> np.ndarray:
    return np.zeros((27, 27), np.int32)


def _index(ch: str) -> int:
    return ALPHABET.index(ch) if ch in ALPHABET else 26


def summarize(matrix: np.ndarray, correct: int, top3_hits: int, total: int, **extra) -> Dict:
    pairs = []
    for i, t in enumerate(ALPHABET):
        for j, p in enumerate(ALPHABET + "?"):
            if i != j and matrix[i, j] > 0:
                pairs.append({"true": t, "pred": p, "count": int(matrix[i, j])})
    pairs.sort(key=lambda d: d["count"], reverse=True)
    confusable = []
    for a, b in CONFUSABLE_PAIRS:
        n = int(matrix[_index(a), _index(b)] + matrix[_index(b), _index(a)])
        if n:
            confusable.append({"pair": f"{a}/{b}", "errors": n})
    return {
        **extra,
        "cells": total,
        "accuracy": correct / max(total, 1),
        "top3_accuracy": top3_hits / max(total, 1),
        "matrix": matrix.tolist(),
        "alphabet": ALPHABET + "?",
        "top_confusions": pairs[:10],
        "confusable_pairs": confusable,
    }


def read_photos(photos: Sequence[str] = PHOTO_SET) -> List[Tuple[str, np.ndarray, int, int]]:
    from ..preprocess import preprocess_pipeline
    from ..t2.detector import run_t2
    from ..t4.lighting import read_binarize

    out = []
    for rel in photos:
        img = cv2.imread(str(ROOT / rel))
        if img is None:
            continue
        grid = run_t2(img, preprocess_pipeline(img))
        if grid.grid_detected:
            out.append((Path(rel).name, read_binarize(grid.rectified_grid), grid.rows, grid.cols))
    return out


def evaluate_photos(recognizer: LetterRecognizer, rectified, truth: Sequence[str]) -> Dict:
    from ..t1_experiments import grid_accuracy

    matrix = _empty_matrix()
    correct = top3_hits = total = 0
    errors: List[Dict] = []
    for name, binary, rows, cols in rectified:
        letters, conf, cands = recognizer.read_grid(binary, rows, cols)
        _, _, rot = grid_accuracy(letters, truth)
        ref = np.rot90(np.array([list(r) for r in truth]), rot // 90)
        if ref.shape != (rows, cols):
            continue
        for r in range(rows):
            for c in range(cols):
                t, got = str(ref[r, c]), letters[r][c]
                matrix[_index(t), _index(got)] += 1
                total += 1
                correct += int(got == t)
                top3 = [ch for ch, _ in cands[r][c][:3]]
                top3_hits += int(t in top3)
                if got != t:
                    errors.append({"photo": name, "cell": [r, c], "true": t, "read": got,
                                   "confidence": round(float(conf[r, c]), 3),
                                   "top3": [[ch, round(float(sc), 3)] for ch, sc in cands[r][c]],
                                   "cause": _likely_cause(t, got, r, c, rows, cols, top3)})
    result = summarize(matrix, correct, top3_hits, total, photos=len(rectified))
    result["errors"] = errors
    return result


def _likely_cause(true: str, read: str, r: int, c: int, rows: int, cols: int,
                  top3: Sequence[str]) -> str:
    if read == "?":
        return "no letter found in the cell (ink lost by the threshold or cut off)"
    pair = {true, read}
    if any(pair == {a, b} for a, b in CONFUSABLE_PAIRS):
        return f"confusable pair {true}/{read} (same outline, small detail differs)"
    if r in (0, rows - 1) or c in (0, cols - 1):
        return "edge cell: letter partly cut off by the grid border / page curve"
    if true in top3:
        return "close template scores: the right letter is in the top-3"
    return "letter shape damaged (broken strokes / blur)"


def error_gallery(rectified, errors: Sequence[Dict], path: Path, limit: int = 24) -> None:
    by_name = {name: (binary, rows, cols) for name, binary, rows, cols in rectified}
    tiles = []
    for e in errors[:limit]:
        binary, rows, cols = by_name[e["photo"]]
        h, w = binary.shape
        r, c = e["cell"]
        cell = binary[r * h // rows:(r + 1) * h // rows, c * w // cols:(c + 1) * w // cols]
        tile = cv2.resize(255 - cell, (96, 96), interpolation=cv2.INTER_NEAREST)
        tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
        tile = cv2.copyMakeBorder(tile, 22, 4, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(tile, f"{e['true']} -> {e['read']}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 200), 1, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        return
    per_row = 8
    blank = np.full_like(tiles[0], 255)
    rows_img = [np.hstack(tiles[i:i + per_row] + [blank] * (per_row - len(tiles[i:i + per_row])))
                for i in range(0, len(tiles), per_row)]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows_img))


def write_analysis(photo: Dict, held_out: Dict, ablation: Dict, path: Path) -> None:
    lines = [
        "# T3 letter reader - confusion matrix and error analysis",
        "",
        "Generated by `python -m ar_wordsearch.t3.evaluate`.",
        "",
        "| Test set | Cells | Top-1 | Top-3 |",
        "|---|---|---|---|",
        f"| Real photos of `example_1` ({photo.get('photos', 0)} photos) | {photo['cells']} | "
        f"{photo['accuracy']*100:.1f}% | {photo['top3_accuracy']*100:.1f}% |",
        f"| Held-out fonts, noise + blur ({held_out.get('grids', 0)} grids) | {held_out['cells']} | "
        f"{held_out['accuracy']*100:.1f}% | {held_out['top3_accuracy']*100:.1f}% |",
        "",
        "## Second feature (holes + pair features)",
        "",
        "| Test set | Without | With |",
        "|---|---|---|",
    ]
    for key, label in (("photos", "Real photos"), ("held_out", "Held-out fonts")):
        a = ablation.get(key)
        if a:
            lines.append(f"| {label} | {a['without']*100:.1f}% | {a['with']*100:.1f}% |")
    lines += ["", "## Most confused pairs", ""]
    for label, res in (("Real photos", photo), ("Held-out fonts", held_out)):
        top = ", ".join(f"{d['true']}->{d['pred']} x{d['count']}" for d in res["top_confusions"][:6])
        lines.append(f"- **{label}:** {top or 'none'}")
    lines += ["", f"## Errors on the real photos ({len(photo['errors'])})", "",
              "| Photo | Cell | True | Read | Confidence | Top-3 | Likely cause |",
              "|---|---|---|---|---|---|---|"]
    for e in photo["errors"]:
        top3 = " ".join(f"{ch} {sc:.2f}" for ch, sc in e["top3"]) or "-"
        lines.append(f"| {e['photo']} | {tuple(e['cell'])} | {e['true']} | {e['read']} | "
                     f"{e['confidence']:.2f} | {top3} | {e['cause']} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_results(result: Dict, out_dir: str | Path, stem: str = "t3_confusion_matrix"
                  ) -> Tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{stem}.json"
    csv_path = out / f"{stem}.csv"
    json_path.write_text(json.dumps(result, indent=2))
    with csv_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        header = ["true\\pred"] + list(result["alphabet"])
        writer.writerow(header)
        for ch, row in zip(result["alphabet"], result["matrix"]):
            writer.writerow([ch] + row)
    return json_path, csv_path


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="T3 confusion matrices and error analysis")
    p.add_argument("--out", default="results")
    p.add_argument("--gallery", default="experiments/t3_errors.png")
    p.add_argument("--grids", type=int, default=10)
    p.add_argument("--size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-photos", action="store_true", help="skip the real-photo evaluation")
    args = p.parse_args(argv)

    with_f, without_f = LetterRecognizer(), LetterRecognizer(second_feature=False)
    dataset = make_dataset(grids=args.grids, size=args.size, seed=args.seed)
    held_out = evaluate(with_f, dataset)
    ablation = {"held_out": {"with": held_out["accuracy"],
                             "without": evaluate(without_f, dataset)["accuracy"]}}
    json_path, csv_path = write_results(held_out, args.out)
    print(f"[T3] held-out fonts: {held_out['cells']} cells  top-1 {held_out['accuracy']*100:.1f}%  "
          f"top-3 {held_out['top3_accuracy']*100:.1f}%")
    print("[T3]   top confusions:",
          ", ".join(f"{d['true']}->{d['pred']} x{d['count']}" for d in held_out["top_confusions"][:5]))
    print(f"[T3]   wrote {json_path} and {csv_path}")

    if args.no_photos:
        return
    from ..t1_experiments import load_truth
    truth = load_truth(ROOT / PHOTO_TRUTH)
    rectified = read_photos()
    photo = evaluate_photos(with_f, rectified, truth)
    ablation["photos"] = {"with": photo["accuracy"],
                          "without": evaluate_photos(without_f, rectified, truth)["accuracy"]}
    json_path, csv_path = write_results(photo, args.out, stem="t3_confusion_photos")
    gallery = Path(args.gallery)
    error_gallery(rectified, photo["errors"], gallery)
    analysis = Path(args.out) / "t3_error_analysis.md"
    write_analysis(photo, held_out, ablation, analysis)
    (Path(args.out) / "t3_second_feature.json").write_text(json.dumps(ablation, indent=2))
    print(f"[T3] real photos: {photo['cells']} cells  top-1 {photo['accuracy']*100:.1f}%  "
          f"top-3 {photo['top3_accuracy']*100:.1f}%  errors {len(photo['errors'])}")
    print("[T3]   top confusions:",
          ", ".join(f"{d['true']}->{d['pred']} x{d['count']}" for d in photo["top_confusions"][:5]))
    print("[T3] second feature: " + ", ".join(
        f"{k} {v['without']*100:.1f}% -> {v['with']*100:.1f}%" for k, v in ablation.items()))
    print(f"[T3] wrote {json_path}, {csv_path}, {gallery}, {analysis}")


if __name__ == "__main__":
    main()
