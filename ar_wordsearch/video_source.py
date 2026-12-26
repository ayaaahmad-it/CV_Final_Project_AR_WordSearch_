from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple, List

import cv2
import numpy as np


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class VideoSource:

    def __init__(self, source: str | int = 0, loop_images: bool = True,
                 loop_video: bool = False):
        self.source = source
        self.loop_images = loop_images
        self.loop_video = loop_video
        self.cap: Optional[cv2.VideoCapture] = None
        self.image_paths: List[str] = []
        self.image_idx: int = 0
        self.still: Optional[np.ndarray] = None
        self.mode: str = "unknown"
        self._open(source)

    def _open(self, source: str | int) -> None:
        if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
            idx = int(source)
            self.cap = cv2.VideoCapture(idx)
            if not self.cap.isOpened():
                raise RuntimeError(f"Cannot open webcam index {idx}")
            self.mode = "camera"
            return

        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Source not found: {source}")

        if path.is_dir():
            self.image_paths = sorted(
                str(p) for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS
            )
            if not self.image_paths:
                raise RuntimeError(f"No images found in {source}")
            self.mode = "images"
            self.image_idx = 0
            return

        if path.suffix.lower() in IMAGE_EXTS:
            self.still = cv2.imread(str(path))
            if self.still is None:
                raise RuntimeError(f"Cannot read image file: {source}")
            self.mode = "image"
            return

        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video file: {source}")
        self.mode = "video"

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self.mode == "image":
            return True, self.still.copy()

        if self.mode == "images":
            if self.image_idx >= len(self.image_paths):
                if self.loop_images:
                    self.image_idx = 0
                else:
                    return False, None
            frame = cv2.imread(self.image_paths[self.image_idx])
            self.image_idx += 1
            ok = frame is not None
            return ok, frame

        assert self.cap is not None
        ok, frame = self.cap.read()
        if not ok and self.mode == "video" and self.loop_video:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        return ok, frame

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    @property
    def fps_hint(self) -> float:
        if self.cap is not None:
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            return fps if fps > 1 else 30.0
        return 10.0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()
