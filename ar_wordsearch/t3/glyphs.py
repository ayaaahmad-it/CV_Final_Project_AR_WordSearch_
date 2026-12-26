from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

GLYPH_SIZE: Tuple[int, int] = (20, 24)

FONTS: Tuple[int, ...] = (
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_TRIPLEX,
    cv2.FONT_HERSHEY_PLAIN,
)
THICKNESSES: Tuple[int, ...] = (3, 4)
FONT_SCALE = 3.2
CANVAS_PX = 140


def isolate_letter(window: np.ndarray, center: Optional[Tuple[float, float]] = None,
                   cell_size: Optional[Tuple[float, float]] = None,
                   min_height: float = 0.3) -> Optional[np.ndarray]:
    ink = (window > 110).astype(np.uint8)
    h, w = ink.shape[:2]
    if not ink.any():
        return None
    cw, ch = cell_size if cell_size is not None else (float(w), float(h))
    cx, cy = center if center is not None else (w / 2.0, h / 2.0)
    speck = 0.004 * cw * ch

    k = max(3, int(round(min(cw, ch) * 0.06)) | 1)
    joined = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, labels, st, cen = cv2.connectedComponentsWithStats(joined, connectivity=8)

    def is_line(i: int) -> bool:
        return st[i, cv2.CC_STAT_HEIGHT] > 1.15 * ch or st[i, cv2.CC_STAT_WIDTH] > 1.15 * cw

    best, best_score = 0, -np.inf
    for i in range(1, n):
        bh, area = st[i, cv2.CC_STAT_HEIGHT], st[i, cv2.CC_STAT_AREA]
        if bh < min_height * ch or area < 2.5 * speck or is_line(i):
            continue
        dist = np.hypot((cen[i][0] - cx) / cw, (cen[i][1] - cy) / ch)
        score = min(bh / ch, 1.0) - 2.0 * dist
        if score > best_score:
            best, best_score = i, score
    if best == 0:
        return None

    x0, y0, bw, bh, _ = st[best]
    x1, y1 = x0 + bw, y0 + bh
    selected = labels == best
    for i in range(1, n):
        if i == best or is_line(i):
            continue
        x, y, pw, ph, area = st[i]
        if area < speck:
            continue
        v_overlap = min(y + ph, y1) - max(y, y0)
        h_gap = max(x - x1, x0 - (x + pw), 0)
        merged_w = max(x + pw, x1) - min(x, x0)
        if v_overlap >= 0.5 * ph and h_gap <= 0.12 * cw and merged_w <= 0.95 * cw:
            selected |= labels == i

    keep = (selected & (ink > 0)).astype(np.uint8)
    m, plabels, pst, _ = cv2.connectedComponentsWithStats(keep, connectivity=8)
    for i in range(1, m):
        if pst[i, cv2.CC_STAT_AREA] < speck:
            keep[plabels == i] = 0
    if not keep.any():
        return None
    ys, xs = np.where(keep > 0)
    letter = np.where(keep > 0, window, 0).astype(np.uint8)
    return letter[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def cell_window(binary: np.ndarray, row: int, col: int, rows: int, cols: int,
                pad: float = 0.3) -> Tuple[np.ndarray, Tuple[float, float], Tuple[float, float]]:
    h, w = binary.shape[:2]
    cw, ch = w / float(cols), h / float(rows)
    x1 = int(max(0, np.floor((col - pad) * cw)))
    x2 = int(min(w, np.ceil((col + 1 + pad) * cw)))
    y1 = int(max(0, np.floor((row - pad) * ch)))
    y2 = int(min(h, np.ceil((row + 1 + pad) * ch)))
    center = ((col + 0.5) * cw - x1, (row + 0.5) * ch - y1)
    return binary[y1:y2, x1:x2], center, (cw, ch)


def glyph_from_letter(letter: Optional[np.ndarray],
                      size: Tuple[int, int] = GLYPH_SIZE) -> Optional[np.ndarray]:
    if letter is None or letter.size == 0:
        return None
    tw, th = size
    sh, sw = letter.shape[:2]
    scale = min(tw / float(sw), th / float(sh))
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    resized = cv2.resize(letter, (nw, nh), interpolation=cv2.INTER_AREA)
    glyph = np.zeros((th, tw), np.uint8)
    y0, x0 = (th - nh) // 2, (tw - nw) // 2
    glyph[y0:y0 + nh, x0:x0 + nw] = resized
    return glyph


def read_cell_glyph(binary: np.ndarray, row: int, col: int, rows: int, cols: int,
                    size: Tuple[int, int] = GLYPH_SIZE) -> Optional[np.ndarray]:
    window, center, cell = cell_window(binary, row, col, rows, cols)
    return glyph_from_letter(isolate_letter(window, center, cell), size)


def normalize_glyph(binary_cell: np.ndarray, size: Tuple[int, int] = GLYPH_SIZE,
                    inset: float = 0.16) -> Optional[np.ndarray]:
    if binary_cell is None or binary_cell.size == 0:
        return None

    h, w = binary_cell.shape[:2]
    ih, iw = int(h * inset), int(w * inset)
    inner = binary_cell[ih:h - ih, iw:w - iw]
    if inner.size == 0:
        inner = binary_cell

    return glyph_from_letter(isolate_letter(inner), size)


def smooth_glyph(glyph: np.ndarray, ksize: int = 3) -> np.ndarray:
    return cv2.GaussianBlur(glyph.astype(np.float32), (ksize, ksize), 0)


FONT_TEMPLATES = Path(__file__).resolve().parent / "font_templates.npz"


def load_font_templates(path: Path = FONT_TEMPLATES) -> List[Tuple[str, np.ndarray]]:
    """Letters drawn beforehand in printed TrueType fonts (see tools/make_font_templates.py).

    Hershey fonts alone are thin and have no serifs, so Georgia or Courier pages were
    read poorly. Only NumPy is needed here; an empty list when the file is missing.
    """
    if not Path(path).exists():
        return []
    data = np.load(path)
    return [(str(ch), img) for ch, img in zip(data["chars"], data["images"])]


def build_template_bank(size: Tuple[int, int] = GLYPH_SIZE,
                        chars: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                        fonts: Sequence[int] = FONTS,
                        thicknesses: Sequence[int] = THICKNESSES,
                        scale: float = FONT_SCALE,
                        canvas_px: int = CANVAS_PX,
                        printed_fonts: bool = True) -> Dict[str, List[np.ndarray]]:
    bank: Dict[str, List[np.ndarray]] = {}
    for ch in chars:
        variants: List[np.ndarray] = []
        for font in fonts:
            for thickness in thicknesses:
                canvas = np.zeros((canvas_px, canvas_px), np.uint8)
                cv2.putText(canvas, ch, (15, canvas_px - 30), font, scale, 255,
                            thickness, cv2.LINE_AA)
                glyph = normalize_glyph(canvas, size=size, inset=0.0)
                if glyph is not None:
                    variants.append(smooth_glyph(glyph))
        if variants:
            bank[ch] = variants
    if printed_fonts:
        for ch, img in load_font_templates():
            if ch not in bank:
                continue
            glyph = normalize_glyph(img, size=size, inset=0.0)
            if glyph is not None:
                bank[ch].append(smooth_glyph(glyph))
    return bank
