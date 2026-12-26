from __future__ import annotations

from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import cv2
import numpy as np

CONFUSABLE_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("O", "Q"), ("O", "D"), ("Q", "D"),
    ("I", "L"), ("U", "V"), ("C", "G"), ("B", "S"), ("B", "E"),
)

DEFAULT_MARGIN = 0.15


def _bin(glyph: np.ndarray) -> np.ndarray:
    return (glyph > 110).astype(np.uint8)


def count_holes(glyph: np.ndarray) -> int:
    b = _bin(glyph)
    if b.sum() == 0:
        return 0
    padded = cv2.copyMakeBorder(b, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    n, _, stats, _ = cv2.connectedComponentsWithStats(1 - padded, connectivity=4)
    h, w = padded.shape
    holes = 0
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        if x == 0 or y == 0 or x + ww >= w or y + hh >= h:
            continue
        if area >= 2:
            holes += 1
    return holes


def aspect_ratio(glyph: np.ndarray) -> float:
    ys, xs = np.where(_bin(glyph) > 0)
    if len(ys) == 0:
        return 0.0
    return float(xs.max() - xs.min() + 1) / float(ys.max() - ys.min() + 1)


def tail(glyph: np.ndarray) -> float:
    b = _bin(glyph).astype(np.float32)
    h, w = b.shape
    return float(b[int(0.85 * h):, int(0.7 * w):].mean())


def corner_fill(glyph: np.ndarray) -> float:
    b = _bin(glyph).astype(np.float32)
    k = max(2, int(0.2 * min(b.shape)))
    return float((b[:k, :k].mean() + b[-k:, :k].mean()) / 2.0)


def bottom_bar(glyph: np.ndarray) -> float:
    b = _bin(glyph).astype(np.float32)
    h, w = b.shape
    return float(b[int(0.8 * h):, int(0.5 * w):].mean())


def bottom_width(glyph: np.ndarray) -> float:
    b = _bin(glyph)
    h, w = b.shape
    cols = np.where(b[int(0.85 * h):, :].sum(axis=0) > 0)[0]
    return float(cols.max() - cols.min() + 1) / w if len(cols) else 0.0


def mid_bar(glyph: np.ndarray) -> float:
    b = _bin(glyph).astype(np.float32)
    h, w = b.shape
    return float(b[int(0.45 * h):int(0.75 * h), int(0.5 * w):int(0.9 * w)].mean())


PAIR_FEATURES: Dict[FrozenSet[str], Callable[[np.ndarray], float]] = {
    frozenset("OQ"): tail,
    frozenset("OD"): corner_fill,
    frozenset("QD"): corner_fill,
    frozenset("IL"): bottom_bar,
    frozenset("UV"): bottom_width,
    frozenset("CG"): mid_bar,
}


def shape_features(glyph: np.ndarray) -> Dict[str, float]:
    return {
        "holes": float(count_holes(glyph)),
        "aspect": aspect_ratio(glyph),
        "tail": tail(glyph),
        "corner_fill": corner_fill(glyph),
        "bottom_bar": bottom_bar(glyph),
        "bottom_width": bottom_width(glyph),
        "mid_bar": mid_bar(glyph),
    }


def build_feature_prototypes(bank: Dict[str, List[np.ndarray]]) -> Dict:
    holes = {ch: int(round(float(np.median([count_holes(t) for t in tpls]))))
             for ch, tpls in bank.items() if tpls}
    pairs: Dict[Tuple[FrozenSet[str], str], float] = {}
    for pair, fn in PAIR_FEATURES.items():
        for ch in pair:
            if bank.get(ch):
                pairs[(pair, ch)] = float(np.mean([fn(t) for t in bank[ch]]))
    return {"holes": holes, "pairs": pairs}


def decide_pair(glyph: np.ndarray, a: str, b: str, prototypes: Dict,
                holes_cache: Optional[List[int]] = None) -> Optional[str]:
    holes = prototypes.get("holes", {})
    if a in holes and b in holes and holes[a] != holes[b]:
        if holes_cache is not None and holes_cache:
            n = holes_cache[0]
        else:
            n = count_holes(glyph)
            if holes_cache is not None:
                holes_cache.append(n)
        if n == holes[a]:
            return a
        if n == holes[b]:
            return b
    pair = frozenset((a, b))
    fn = PAIR_FEATURES.get(pair)
    pv = prototypes.get("pairs", {})
    if fn is not None and (pair, a) in pv and (pair, b) in pv:
        f = fn(glyph)
        return a if abs(f - pv[(pair, a)]) <= abs(f - pv[(pair, b)]) else b
    return None


def refine_candidates(glyph: np.ndarray,
                      candidates: Sequence[Tuple[str, float]],
                      prototypes: Optional[Dict] = None,
                      margin: float = DEFAULT_MARGIN) -> List[Tuple[str, float]]:
    ranked = sorted(candidates, key=lambda t: t[1], reverse=True)
    if len(ranked) < 2 or not prototypes:
        return ranked
    holes_cache: List[int] = []
    for cand in list(ranked[1:3]):
        best = ranked[0]
        if best[1] - cand[1] >= margin:
            break
        if decide_pair(glyph, best[0], cand[0], prototypes, holes_cache) == cand[0]:
            ranked.remove(cand)
            ranked.insert(0, cand)
    return ranked


__all__ = [
    "CONFUSABLE_PAIRS",
    "DEFAULT_MARGIN",
    "PAIR_FEATURES",
    "count_holes",
    "aspect_ratio",
    "shape_features",
    "build_feature_prototypes",
    "decide_pair",
    "refine_candidates",
]
