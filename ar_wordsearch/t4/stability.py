from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def laplacian_variance(gray: np.ndarray) -> float:
    if gray is None or gray.size == 0:
        return 0.0
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def is_motion_blurred(gray: np.ndarray, threshold: float = 60.0) -> bool:
    return laplacian_variance(gray) < float(threshold)


class LetterVoter:

    def __init__(self, rows: int, cols: int):
        self.rows = int(rows)
        self.cols = int(cols)
        self.frames = 0
        self.votes: List[List[Dict[str, float]]] = [
            [dict() for _ in range(self.cols)] for _ in range(self.rows)
        ]
        self.cand_votes: List[List[Dict[str, float]]] = [
            [dict() for _ in range(self.cols)] for _ in range(self.rows)
        ]

    def add(self, letters: Sequence[Sequence[str]],
            confidence: Optional[np.ndarray] = None,
            candidates: Optional[Sequence[Sequence[Sequence]]] = None) -> None:
        for r in range(min(self.rows, len(letters))):
            row = letters[r]
            for c in range(min(self.cols, len(row))):
                ch = row[c]
                if candidates is not None and r < len(candidates) and c < len(candidates[r]):
                    acc = self.cand_votes[r][c]
                    for cand_ch, score in candidates[r][c] or ():
                        acc[cand_ch] = acc.get(cand_ch, 0.0) + float(score)
                if not ch or ch == "?":
                    continue
                w = 1.0
                if confidence is not None and confidence.shape[0] > r and confidence.shape[1] > c:
                    w = max(0.05, float(confidence[r, c]))
                cell = self.votes[r][c]
                cell[ch] = cell.get(ch, 0.0) + w
        self.frames += 1

    def candidates(self, k: int = 3) -> List[List[List[Tuple[str, float]]]]:
        n = float(max(self.frames, 1))
        out = []
        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                acc = self.cand_votes[r][c]
                ranked = sorted(acc.items(), key=lambda t: t[1], reverse=True)[:k]
                row.append([(ch, sc / n) for ch, sc in ranked])
            out.append(row)
        return out

    def result(self) -> Tuple[List[List[str]], np.ndarray]:
        letters: List[List[str]] = []
        conf = np.zeros((self.rows, self.cols), np.float32)
        for r in range(self.rows):
            row: List[str] = []
            for c in range(self.cols):
                cell = self.votes[r][c]
                if not cell:
                    row.append("?")
                    continue
                ch = max(cell, key=cell.get)
                total = sum(cell.values())
                row.append(ch)
                conf[r, c] = cell[ch] / total if total > 0 else 0.0
            letters.append(row)
        return letters, conf

    @property
    def is_ready(self) -> bool:
        return self.frames > 0


__all__ = ["laplacian_variance", "is_motion_blurred", "LetterVoter"]
