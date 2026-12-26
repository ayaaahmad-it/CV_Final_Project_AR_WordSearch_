from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .projection import ARProjector

PALETTE: List[Tuple[int, int, int]] = [
    (60, 200, 60), (255, 150, 40), (40, 140, 255), (200, 80, 230),
    (40, 210, 230), (230, 200, 40), (140, 90, 255), (60, 120, 200),
    (200, 60, 140), (110, 220, 160),
]
MISSING_COLOR = (150, 150, 150)

STATE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "SEARCH": (0, 180, 255),
    "LOCK": (0, 220, 255),
    "READ": (255, 220, 80),
    "TRACK": (80, 220, 80),
    "LOST": (60, 60, 255),
}

STATUS_BAR_H = 74


def word_colors(recognition) -> Dict[str, Tuple[int, int, int]]:
    order: List[str] = []
    if recognition is not None:
        order = [r.word for r in getattr(recognition, "word_results", [])] or \
                [m.word for m in recognition.word_matches]
    return {w: PALETTE[i % len(PALETTE)] for i, w in enumerate(order)}


class OverlayLayer:

    def __init__(self, opacity: float = 0.5, width_frac: float = 0.62):
        self.opacity = float(opacity)
        self.width_frac = float(width_frac)
        self.key = None
        self.canvas: Optional[np.ndarray] = None
        self.alpha: Optional[np.ndarray] = None
        self.word_masks: Dict[str, np.ndarray] = {}
        self.rebuilds = 0

    @staticmethod
    def _key(recognition, warp_w: int, warp_h: int):
        return (int(warp_w), int(warp_h), recognition.rows, recognition.cols,
                tuple((m.word, tuple(map(tuple, m.cells)), m.approximate)
                      for m in recognition.word_matches))

    def update(self, recognition, warp_w: int, warp_h: int) -> bool:
        key = self._key(recognition, warp_w, warp_h)
        if key == self.key:
            return False
        self.key = key
        self.rebuilds += 1
        h, w = int(warp_h), int(warp_w)
        rows, cols = max(recognition.rows, 1), max(recognition.cols, 1)
        cw, ch = w / cols, h / rows
        thick = max(3, int(round(self.width_frac * min(cw, ch))))
        colors = word_colors(recognition)
        canvas = np.zeros((h, w, 3), np.uint8)
        alpha = np.zeros((h, w), np.float32)
        self.word_masks = {}
        for m in recognition.word_matches:
            pts = [(int(round((c + 0.5) * cw)), int(round((r + 0.5) * ch))) for r, c in m.cells]
            mask = np.zeros((h, w), np.uint8)
            cv2.line(mask, pts[0], pts[-1], 255, thick, cv2.LINE_AA)
            for p in (pts[0], pts[-1]):
                cv2.circle(mask, p, thick // 2, 255, -1, cv2.LINE_AA)
            a = mask.astype(np.float32) / 255.0
            color = colors.get(m.word, PALETTE[0])
            canvas[a > 0] = color
            alpha = np.maximum(alpha, a * self.opacity)
            self.word_masks[m.word] = cv2.resize(mask, (max(1, w // 4), max(1, h // 4)),
                                                 interpolation=cv2.INTER_AREA)
        self.canvas, self.alpha = canvas, alpha
        self.alpha8 = np.round(alpha * 255.0).astype(np.uint8)
        return True

    def visible_words(self, occlusion: Optional[np.ndarray]) -> List[str]:
        if occlusion is None:
            return list(self.word_masks)
        out = []
        for word, mask in self.word_masks.items():
            occ = cv2.resize(occlusion, (mask.shape[1], mask.shape[0]),
                             interpolation=cv2.INTER_NEAREST)
            if np.any((mask > 127) & (occ < 0.5)):
                out.append(word)
        return out

    def project(self, frame: np.ndarray, H_inv: np.ndarray,
                occlusion: Optional[np.ndarray] = None) -> int:
        if self.canvas is None or not self.word_masks:
            return 0
        h, w = self.canvas.shape[:2]
        fh, fw = frame.shape[:2]
        corners = cv2.perspectiveTransform(
            np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2),
            np.asarray(H_inv, np.float64)).reshape(-1, 2)
        x0, y0 = np.floor(corners.min(axis=0)).astype(int)
        x1, y1 = np.ceil(corners.max(axis=0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, fw), min(y1, fh)
        if x1 <= x0 or y1 <= y0:
            return 0
        alpha = self.alpha8
        if occlusion is not None:
            occ = cv2.resize(occlusion.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            alpha = alpha.copy()
            alpha[occ > 0] = 0
        T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64) @ H_inv
        size = (x1 - x0, y1 - y0)
        a = cv2.warpPerspective(alpha, T, size, flags=cv2.INTER_LINEAR)
        nz = np.nonzero(a)
        if not len(nz[0]):
            return 0
        col = cv2.warpPerspective(self.canvas, T, size, flags=cv2.INTER_NEAREST)
        roi = frame[y0:y1, x0:x1]
        av = a[nz].astype(np.uint16)[:, None]
        roi[nz] = ((roi[nz].astype(np.uint16) * (255 - av) + col[nz].astype(np.uint16) * av)
                   // 255).astype(np.uint8)
        return int(np.count_nonzero(a > 12))


def _draw_status_bar(frame: np.ndarray, state: str, recognition, fps: float,
                     message: str, reproj: float = 0.0,
                     detection_ratio: float = 0.0) -> List[str]:
    h, w = frame.shape[:2]
    bar_h = min(STATUS_BAR_H, h)
    panel = frame.copy()
    cv2.rectangle(panel, (0, 0), (w, bar_h), (18, 18, 18), -1)
    cv2.addWeighted(panel, 0.82, frame, 0.18, 0, frame)

    col = STATE_COLORS.get(state, (200, 200, 200))
    line1 = f"AR Tracking: {state}"
    cv2.putText(frame, line1, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, col, 2, cv2.LINE_AA)
    perf_line = f"FPS {fps:4.1f}  reproj {reproj:4.2f}px  detect {detection_ratio*100:3.0f}%"
    cv2.putText(frame, perf_line, (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (220, 220, 220), 1, cv2.LINE_AA)

    x_start = max(300, int(w * 0.3))
    tokens: List[Tuple[str, Tuple[int, int, int], bool]] = []
    found, missing = [], []
    if recognition is not None:
        colors = word_colors(recognition)
        results = getattr(recognition, "word_results", []) or []
        if results:
            for r in results:
                if r.found:
                    label = r.word + ("?" if r.best.approximate else "")
                    tokens.append((label, colors[r.word], False))
                    found.append(label)
                else:
                    tokens.append((r.word, MISSING_COLOR, True))
                    missing.append(r.word)
        else:
            for m in recognition.word_matches:
                tokens.append((m.word, colors.get(m.word, PALETTE[0]), False))
                found.append(m.word)
    x, y = x_start, 30
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.55
    for text, color, strike in tokens:
        (tw, th), _ = cv2.getTextSize(text, font, scale, 2)
        if x + tw > w - 10 and x > x_start:
            x, y = x_start, y + 28
        cv2.putText(frame, text, (x, y), font, scale, color, 2, cv2.LINE_AA)
        if strike:
            cv2.line(frame, (x, y - th // 2), (x + tw, y - th // 2), color, 1, cv2.LINE_AA)
        x += tw + 14
    if not tokens and message:
        cv2.putText(frame, message, (x_start, 30), font, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    elif message and y < 58:
        cv2.putText(frame, message, (x_start, 58), font, 0.45, (170, 170, 170), 1, cv2.LINE_AA)
    line2 = f"Found ({len(found)}): {' '.join(found) or '-'}"
    if missing:
        line2 += f" | Not found: {' '.join(missing)}"
    return [line1, line2, perf_line]


_DEFAULT_LAYER = OverlayLayer()


def render(frame: np.ndarray, tracker, recognition, warp_w: int, warp_h: int,
           fps: float = 0.0, draw_grid_outline: bool = False,
           draw_tracked_points: bool = False, layer: Optional[OverlayLayer] = None,
           occlusion: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict]:
    frame = frame.copy()
    layer = layer if layer is not None else _DEFAULT_LAYER
    state = tracker.state.value if hasattr(tracker.state, "value") else str(tracker.state)
    words = recognition.words() if recognition is not None else []
    reproj = float(getattr(tracker, "reprojection_error", 0.0))
    reliable = bool(tracker.is_reliable) and recognition is not None
    if reliable and not tracker.reprojection_ok():
        reliable = False

    info: Dict = {
        "state": state,
        "reliable": reliable,
        "words": words,
        "drawn_words": [],
        "overlay_cells": 0,
        "overlay_pixels": 0,
        "covered_share": float(np.mean(occlusion > 0.5)) if occlusion is not None else 0.0,
        "reprojection_error": reproj,
        "status_lines": [],
    }

    if reliable:
        _, H_inv = tracker.homography(warp_w, warp_h)
        if H_inv is not None:
            info["canvas_rebuilt"] = layer.update(recognition, warp_w, warp_h)
            if draw_grid_outline and tracker.corners is not None:
                cv2.polylines(frame, [tracker.corners.astype(np.int32)], True,
                              (90, 90, 90), 1, cv2.LINE_AA)
            if draw_tracked_points and getattr(tracker, "_pts", None) is not None:
                for p in tracker._pts.reshape(-1, 2):
                    cv2.circle(frame, (int(p[0]), int(p[1])), 2, (0, 255, 255), -1)
            info["overlay_pixels"] = layer.project(frame, H_inv, occlusion)
            visible = set(layer.visible_words(occlusion))
            for m in recognition.word_matches:
                if m.word in visible:
                    info["drawn_words"].append(m.word)
                    info["overlay_cells"] += len(m.cells)

    message = "" if reliable else "overlays hidden (pose not trusted)"
    info["status_lines"] = _draw_status_bar(
        frame, state, recognition, fps, message, reproj,
        float(getattr(tracker, "detection_ratio", 0.0)),
    )
    return frame, info


def render_debug(frame: np.ndarray, tracker, recognition,
                 warp_w: int, warp_h: int, rectified: Optional[np.ndarray] = None,
                 extra: Optional[Dict] = None,
                 occlusion: Optional[np.ndarray] = None) -> np.ndarray:
    h, w = frame.shape[:2]
    panel = frame.copy()
    if tracker.corners is not None:
        cv2.polylines(panel, [tracker.corners.astype(np.int32)], True, (0, 255, 0), 2)
    pts = getattr(tracker, "_pts", None)
    if pts is not None:
        for p in pts.reshape(-1, 2):
            cv2.circle(panel, (int(p[0]), int(p[1])), 2, (0, 255, 255), -1)

    lines = [
        f"state      : {tracker.state.value}",
        f"reproj err : {tracker.reprojection_error:.2f} px",
        f"inliers    : {tracker.inlier_ratio*100:.0f}%",
        f"detection  : {tracker.detection_ratio*100:.1f}% of frames",
        f"blur skips : {tracker.blur_skipped}",
    ]
    if extra:
        lines += [f"{k:<11}: {v}" for k, v in extra.items()]
    y = 20
    for line in lines:
        cv2.putText(panel, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (240, 240, 240), 1, cv2.LINE_AA)
        y += 18

    tiles = [panel]
    if rectified is not None:
        tile = cv2.resize(rectified, (max(200, w // 2), max(200, h // 2)))
        if tile.ndim == 2:
            tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
        if occlusion is not None:
            occ = cv2.resize(occlusion.astype(np.float32), (tile.shape[1], tile.shape[0]))
            tile[occ > 0.5] = (0.5 * tile[occ > 0.5] + np.array([0, 0, 127])).astype(np.uint8)
        tiles.append(tile)
    if recognition is not None:
        text = " ".join(recognition.words()) or "-"
        cv2.putText(tiles[0], f"words: {text}", (12, y + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 255, 180), 1, cv2.LINE_AA)
    height = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, height - t.shape[0], 0, 0,
                                cv2.BORDER_CONSTANT, value=(30, 30, 30)) for t in tiles]
    return np.hstack(tiles)


__all__ = ["OverlayLayer", "PALETTE", "STATE_COLORS", "MISSING_COLOR", "word_colors",
           "render", "render_debug"]
