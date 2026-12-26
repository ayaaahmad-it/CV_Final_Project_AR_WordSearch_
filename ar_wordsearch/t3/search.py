from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

DIRECTIONS: List[Tuple[int, int]] = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1), (0, 1),
    (1, -1), (1, 0), (1, 1),
]

DIRECTION_NAMES: Dict[Tuple[int, int], str] = {
    (0, 1): "right", (0, -1): "left", (1, 0): "down", (-1, 0): "up",
    (1, 1): "down-right", (-1, -1): "up-left", (1, -1): "down-left", (-1, 1): "up-right",
}

SUBSTITUTION_PENALTY = 0.25
DEFAULT_AMBIGUITY = 0.15
LOW_CONFIDENCE = 0.7

FOUND, DOUBT, NOT_FOUND = "found", "found with doubt", "not found"


@dataclass
class WordMatch:

    word: str
    cells: List[Tuple[int, int]] = field(default_factory=list)
    score: float = 1.0
    mismatches: int = 0
    substituted: List[Tuple[int, int]] = field(default_factory=list)

    @property
    def approximate(self) -> bool:
        return self.mismatches > 0

    @property
    def status(self) -> str:
        return DOUBT if self.approximate else FOUND

    @property
    def start(self) -> Tuple[int, int]:
        return self.cells[0]

    @property
    def end(self) -> Tuple[int, int]:
        return self.cells[-1]

    @property
    def direction(self) -> Tuple[int, int]:
        if len(self.cells) < 2:
            return (0, 0)
        (r0, c0), (r1, c1) = self.cells[0], self.cells[1]
        return (r1 - r0, c1 - c0)

    @property
    def direction_name(self) -> str:
        return DIRECTION_NAMES.get(self.direction, "-")

    def to_dict(self) -> Dict:
        return {
            "start": list(self.start),
            "direction": self.direction_name,
            "cells": [list(c) for c in self.cells],
            "score": round(float(self.score), 4),
            "substituted_cells": [list(c) for c in self.substituted],
        }


@dataclass
class WordResult:

    word: str
    matches: List[WordMatch] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return bool(self.matches)

    @property
    def status(self) -> str:
        return self.matches[0].status if self.matches else NOT_FOUND

    @property
    def best(self) -> Optional[WordMatch]:
        return self.matches[0] if self.matches else None

    @property
    def start(self) -> Optional[Tuple[int, int]]:
        return self.best.start if self.best else None

    @property
    def direction(self) -> Optional[str]:
        return self.best.direction_name if self.best else None

    @property
    def cells(self) -> List[Tuple[int, int]]:
        return list(self.best.cells) if self.best else []

    def to_dict(self) -> Dict:
        return {
            "word": self.word,
            "status": self.status,
            "found": self.found,
            "start": list(self.start) if self.start else None,
            "direction": self.direction,
            "cells": [list(c) for c in self.cells],
            "occurrences": [m.to_dict() for m in self.matches],
        }


def is_palindrome(word: str) -> bool:
    w = word.strip().upper()
    return len(w) > 1 and w == w[::-1]


def _candidate_map(cell_candidates) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for item in cell_candidates or ():
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            out[str(item[0])] = float(item[1])
        else:
            out[str(item)] = 0.0
    return out


def _runs(rows: int, cols: int, length: int):
    for r in range(rows):
        for c in range(cols):
            for dr, dc in DIRECTIONS:
                er, ec = r + dr * (length - 1), c + dc * (length - 1)
                if 0 <= er < rows and 0 <= ec < cols:
                    yield [(r + dr * k, c + dc * k) for k in range(length)]


def _cell_conf(confidence, cells) -> List[float]:
    if confidence is None:
        return [1.0] * len(cells)
    return [float(confidence[r, c]) for r, c in cells]


def _exact(letters, word, confidence, min_conf) -> List[WordMatch]:
    rows, cols = len(letters), len(letters[0]) if letters else 0
    out: List[WordMatch] = []
    seen = set()
    for cells in _runs(rows, cols, len(word)):
        if any(letters[r][c] != word[k] for k, (r, c) in enumerate(cells)):
            continue
        conf = _cell_conf(confidence, cells)
        if min(conf) < min_conf:
            continue
        key = frozenset(cells)
        if key in seen:
            continue
        seen.add(key)
        out.append(WordMatch(word, cells, float(np.mean(conf)), 0))
    out.sort(key=lambda m: -m.score)
    return out


def _tolerant(letters, word, confidence, candidates, max_subs, ambiguity
              ) -> Optional[WordMatch]:
    rows, cols = len(letters), len(letters[0]) if letters else 0
    best: Optional[WordMatch] = None
    for cells in _runs(rows, cols, len(word)):
        wrong = [k for k, (r, c) in enumerate(cells) if letters[r][c] != word[k]]
        if not wrong or len(wrong) > max_subs:
            continue
        score = 1.0
        for k in wrong:
            r, c = cells[k]
            cmap = _candidate_map(candidates[r][c])
            read = letters[r][c]
            if word[k] not in cmap:
                score = -1.0
                break
            top = cmap.get(read, max(cmap.values()))
            expected = cmap[word[k]]
            weak = top < LOW_CONFIDENCE or expected >= top
            if top - expected > ambiguity or not weak:
                score = -1.0
                break
            score = min(score, cmap[word[k]] / max(top, 1e-6))
        if score < 0:
            continue
        conf = float(np.mean(_cell_conf(confidence, cells)))
        score = conf * score * (1.0 - SUBSTITUTION_PENALTY * len(wrong))
        cand = WordMatch(word, cells, score, len(wrong), [cells[k] for k in wrong])
        if best is None or (cand.mismatches, -cand.score) < (best.mismatches, -best.score):
            best = cand
    return best


def search_words(letters: Sequence[Sequence[str]], words: Sequence[str],
                 confidence: Optional[np.ndarray] = None,
                 candidates: Optional[Sequence[Sequence[Sequence]]] = None,
                 max_substitutions: int = 2, min_conf: float = 0.0,
                 ambiguity: float = DEFAULT_AMBIGUITY) -> List[WordResult]:
    results: List[WordResult] = []
    done = set()
    for raw in words:
        word = raw.strip().upper()
        if not word or word in done:
            continue
        done.add(word)
        matches = _exact(letters, word, confidence, min_conf)
        if not matches and candidates is not None and max_substitutions > 0:
            limit = min(int(max_substitutions), len(word) // 3)
            if limit > 0:
                m = _tolerant(letters, word, confidence, candidates, limit, ambiguity)
                if m is not None:
                    matches = [m]
        results.append(WordResult(word, matches))
    return results


def find_words(letters: Sequence[Sequence[str]], words: Sequence[str],
               confidence: Optional[np.ndarray] = None,
               min_conf: float = 0.0,
               candidates: Optional[Sequence[Sequence[Sequence]]] = None,
               max_substitutions: int = 0,
               ambiguity: float = DEFAULT_AMBIGUITY) -> List[WordMatch]:
    return [res.best for res in search_words(
        letters, words, confidence=confidence, candidates=candidates,
        max_substitutions=max_substitutions, min_conf=min_conf, ambiguity=ambiguity)
        if res.found]


def search_summary(matches: Sequence[WordMatch]) -> Dict[str, int]:
    return {
        "total": len(matches),
        "exact": sum(1 for m in matches if not m.approximate),
        "approximate": sum(1 for m in matches if m.approximate),
        "palindromes": sum(1 for m in matches if is_palindrome(m.word)),
    }
