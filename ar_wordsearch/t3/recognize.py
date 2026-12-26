from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .features import build_feature_prototypes, refine_candidates
from .glyphs import GLYPH_SIZE, build_template_bank, read_cell_glyph, smooth_glyph
from .search import FOUND, WordMatch, WordResult, search_summary, search_words

ORIENTATIONS: Tuple[int, ...] = (0, 90, 180, 270)


class LetterRecognizer:

    def __init__(self, size: Tuple[int, int] = GLYPH_SIZE, top_k: int = 3,
                 second_feature: bool = True):
        self.size = size
        self.top_k = int(top_k)
        self.second_feature = bool(second_feature)
        self.bank: Dict[str, List[np.ndarray]] = build_template_bank(size=size)
        chars: List[str] = []
        rows: List[np.ndarray] = []
        for ch, templates in self.bank.items():
            for t in templates:
                v = t.reshape(-1).astype(np.float32)
                v = v - v.mean()
                n = float(np.linalg.norm(v)) + 1e-6
                rows.append(v / n)
                chars.append(ch)
        self._template_matrix = np.asarray(rows, np.float32)
        self._template_chars = np.asarray(chars)
        self.prototypes = build_feature_prototypes(self.bank)

    def scores(self, glyph: np.ndarray) -> Dict[str, float]:
        g = smooth_glyph(glyph).reshape(-1).astype(np.float32)
        g = g - g.mean()
        gn = float(np.linalg.norm(g)) + 1e-6
        corr = self._template_matrix @ (g / gn)
        best: Dict[str, float] = {}
        for ch, value in zip(self._template_chars, corr):
            if ch not in best or value > best[ch]:
                best[ch] = float(value)
        return best

    def classify_topk(self, glyph: np.ndarray,
                      k: Optional[int] = None) -> List[Tuple[str, float]]:
        k = self.top_k if k is None else int(k)
        scores = self.scores(glyph)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        shortlist = [(str(ch), float(sc)) for ch, sc in ranked[:max(k * 3, 8)]]
        if not self.second_feature:
            return shortlist[:k]
        refined = refine_candidates(glyph, shortlist, self.prototypes)
        return refined[:k]

    def classify(self, glyph: np.ndarray) -> Tuple[str, float]:
        top = self.classify_topk(glyph, k=1)
        return (top[0] if top else ("?", -1.0))

    def read_grid(self, rectified_binary: np.ndarray, rows: int, cols: int
                  ) -> Tuple[List[List[str]], np.ndarray, List[List[List[Tuple[str, float]]]]]:
        h, w = rectified_binary.shape[:2]
        letters: List[List[str]] = []
        confidence = np.zeros((rows, cols), np.float32)
        candidates: List[List[List[Tuple[str, float]]]] = []
        for r in range(rows):
            row: List[str] = []
            cand_row: List[List[Tuple[str, float]]] = []
            for c in range(cols):
                glyph = read_cell_glyph(rectified_binary, r, c, rows, cols, size=self.size)
                if glyph is None:
                    row.append("?")
                    cand_row.append([])
                    confidence[r, c] = 0.0
                else:
                    top = self.classify_topk(glyph)
                    row.append(top[0][0])
                    cand_row.append(top)
                    confidence[r, c] = top[0][1]
            letters.append(row)
            candidates.append(cand_row)
        return letters, confidence, candidates


@dataclass
class RecognitionResult:
    letters: List[List[str]]
    confidence: np.ndarray
    word_matches: List[WordMatch] = field(default_factory=list)
    rows: int = 0
    cols: int = 0
    candidates: List = field(default_factory=list)
    rotation: int = 0
    word_results: List[WordResult] = field(default_factory=list)

    def words(self) -> List[str]:
        return [m.word for m in self.word_matches]

    def missing(self) -> List[str]:
        return [r.word for r in self.word_results if not r.found]

    def summary(self) -> Dict[str, int]:
        return search_summary(self.word_matches)

    def report(self) -> List[Dict]:
        return [r.to_dict() for r in self.word_results]


def _rotate(binary: np.ndarray, rotation: int) -> np.ndarray:
    if rotation == 90:
        return cv2.rotate(binary, cv2.ROTATE_90_CLOCKWISE)
    if rotation == 180:
        return cv2.rotate(binary, cv2.ROTATE_180)
    if rotation == 270:
        return cv2.rotate(binary, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return binary


def _rotated_dims(rows: int, cols: int, rotation: int) -> Tuple[int, int]:
    return (cols, rows) if rotation in (90, 270) else (rows, cols)


def _map_cells_back(cells: Sequence[Tuple[int, int]], rows: int, cols: int,
                    rotation: int) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for (r, c) in cells:
        if rotation == 0:
            out.append((r, c))
        elif rotation == 90:
            out.append((rows - 1 - c, r))
        elif rotation == 180:
            out.append((rows - 1 - r, cols - 1 - c))
        else:
            out.append((c, cols - 1 - r))
    return out


def _to_original(grid: Sequence[Sequence], rows: int, cols: int, rotation: int) -> List[List]:
    out: List[List] = [[None] * cols for _ in range(rows)]
    for r, row in enumerate(grid):
        for c, value in enumerate(row):
            (orow, ocol), = _map_cells_back([(r, c)], rows, cols, rotation)
            out[orow][ocol] = value
    return out


def _read_orientation(rectified_binary: np.ndarray, rows: int, cols: int,
                      rotation: int, words: Sequence[str],
                      recognizer: LetterRecognizer, min_conf: float,
                      max_substitutions: int):
    img = _rotate(rectified_binary, rotation)
    r, c = _rotated_dims(rows, cols, rotation)
    letters, confidence, candidates = recognizer.read_grid(img, r, c)
    results = search_words(letters, words, confidence=confidence, candidates=candidates,
                           max_substitutions=max_substitutions, min_conf=min_conf)
    for res in results:
        for m in res.matches:
            m.cells = _map_cells_back(m.cells, rows, cols, rotation)
            m.substituted = _map_cells_back(m.substituted, rows, cols, rotation)
    exact = sum(1 for res in results if res.status == FOUND)
    found = sum(1 for res in results if res.found)
    score = (exact, found, float(np.mean(confidence)) if confidence.size else 0.0)
    letters_o = _to_original(letters, rows, cols, rotation)
    conf_o = np.array(_to_original(confidence.tolist(), rows, cols, rotation), np.float32)
    cands_o = _to_original(candidates, rows, cols, rotation)
    return letters_o, conf_o, cands_o, results, score


def solve_grid(rectified_binary: np.ndarray, rows: int, cols: int,
               words: Sequence[str], recognizer: Optional[LetterRecognizer] = None,
               min_conf: float = 0.0, max_substitutions: int = 2,
               orientations: Sequence[int] = ORIENTATIONS) -> RecognitionResult:
    recognizer = recognizer or LetterRecognizer()
    best = None
    for rotation in orientations:
        letters, confidence, candidates, results, score = _read_orientation(
            rectified_binary, rows, cols, rotation, words,
            recognizer, min_conf, max_substitutions)
        if best is None or score > best[4]:
            best = (letters, confidence, candidates, results, score, rotation)
    letters, confidence, candidates, results, _, rotation = best
    return RecognitionResult(
        letters=letters,
        confidence=confidence,
        word_matches=[res.best for res in results if res.found],
        word_results=results,
        rows=rows,
        cols=cols,
        candidates=candidates,
        rotation=rotation,
    )
