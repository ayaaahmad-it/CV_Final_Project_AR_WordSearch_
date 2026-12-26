from __future__ import annotations

from enum import Enum
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

from . import lighting
from .stability import is_motion_blurred, laplacian_variance


class TrackingState(str, Enum):
    SEARCH = "SEARCH"
    LOCK = "LOCK"
    READ = "READ"
    TRACK = "TRACK"
    LOST = "LOST"


_LK_PARAMS = dict(winSize=(21, 21), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


class GridTracker:

    def __init__(self, lock_frames: int = 3, lost_frames: int = 4,
                 alpha: float = 0.5, read_frames: int = 3,
                 max_reproj_err: float = 3.0, occlusion_ratio: float = 0.6,
                 blur_threshold: float = 60.0, max_corners: int = 120,
                 lock_tol: float = 0.08, refresh_ratio: float = 0.6,
                 refresh_cooldown: int = 15, steady_frac: float = 0.01,
                 max_blur_frames: int = 8, blur_rel: float = 0.5,
                 reanchor_frac: float = 0.015, replenish_ratio: float = 0.75,
                 replenish_cooldown: int = 5):
        self.lock_frames = max(1, int(lock_frames))
        self.lost_frames = max(1, int(lost_frames))
        self.read_frames = max(1, int(read_frames))
        self.alpha = float(np.clip(alpha, 0.05, 1.0))
        self.max_reproj_err = float(max_reproj_err)
        self.occlusion_ratio = float(np.clip(occlusion_ratio, 0.0, 0.95))
        self.min_inlier_ratio = 1.0 - self.occlusion_ratio
        self.blur_threshold = float(blur_threshold)
        self.max_corners = int(max_corners)
        self.lock_tol = float(lock_tol)
        self.refresh_ratio = float(refresh_ratio)
        self.refresh_cooldown = int(refresh_cooldown)
        self.steady_frac = float(steady_frac)
        self.reanchor_frac = float(reanchor_frac)
        # Points lost under a hand or to normal drift are replaced from the visible
        # paper, so slow point loss never ends in LOST. exclude_provider may return a
        # frame-sized mask (non-zero = occluded) where no new point is taken.
        self.replenish_ratio = float(replenish_ratio)
        self.replenish_cooldown = max(0, int(replenish_cooldown))
        self.exclude_provider: Optional[Callable[[], Optional[np.ndarray]]] = None
        self.replenishes = 0
        self._replenish_wait = 0
        self._check_only = False
        self.max_blur_frames = int(max_blur_frames)
        self._blur_run = 0
        self.blur_rel = float(blur_rel)
        self.sharpness = 0.0
        self._sharp_ref: Optional[float] = None

        self.state: TrackingState = TrackingState.SEARCH
        self.corners: Optional[np.ndarray] = None
        self.raw_corners: Optional[np.ndarray] = None
        self.velocity = np.zeros((4, 2), np.float32)
        self.motion = 0.0
        self.reprojection_error = 0.0
        self.inlier_ratio = 0.0
        self.points_lost_now = 0.0
        self.blurred = False

        self.frames = 0
        self.detection_runs = 0
        self.track_frames = 0
        self.blur_skipped = 0
        self.refreshes = 0
        self.reanchors = 0

        self._prev_gray: Optional[np.ndarray] = None
        self._pts: Optional[np.ndarray] = None
        self._key_pts: Optional[np.ndarray] = None
        self._key_corners: Optional[np.ndarray] = None
        self._key_count = 0
        self._lock_ref: Optional[np.ndarray] = None
        self._lock_count = 0
        self._read_count = 0
        self._miss = 0
        self._refresh = False
        self._check_only = False
        self._cooldown = 0

    @property
    def wants_detection(self) -> bool:
        if self.state in (TrackingState.SEARCH, TrackingState.LOST, TrackingState.LOCK):
            return True
        return self.state == TrackingState.TRACK and self._refresh

    @property
    def refresh_pending(self) -> bool:
        return self._refresh

    @property
    def is_reliable(self) -> bool:
        return self.state in (TrackingState.READ, TrackingState.TRACK) and self._blur_run <= 2

    @property
    def detection_ratio(self) -> float:
        return self.detection_runs / float(max(self.frames, 1))

    @property
    def needs_read(self) -> bool:
        return self.state == TrackingState.READ

    @property
    def is_steady(self) -> bool:
        if self.raw_corners is None:
            return False
        return self.motion <= self.steady_frac * self._diag(self.raw_corners)

    @property
    def ready_to_read(self) -> bool:
        return self.state == TrackingState.READ and not self.blurred and self.is_steady

    def reset(self) -> None:
        self.state = TrackingState.SEARCH
        self.corners = None
        self.raw_corners = None
        self.velocity = np.zeros((4, 2), np.float32)
        self.motion = 0.0
        self.reprojection_error = 0.0
        self.inlier_ratio = 0.0
        self._prev_gray = None
        self._pts = self._key_pts = self._key_corners = None
        self._lock_ref = None
        self._lock_count = 0
        self._read_count = 0
        self._miss = 0
        self._refresh = False
        self._cooldown = 0
        self._blur_run = 0

    def restart_read(self) -> None:
        if self.state in (TrackingState.READ, TrackingState.TRACK):
            self.state = TrackingState.READ
            self._read_count = 0

    def update(self, frame_bgr: np.ndarray,
               detected_corners: Optional[np.ndarray] = None) -> TrackingState:
        self.frames += 1
        if self.wants_detection:
            self.detection_runs += 1
        raw_gray = lighting.to_gray(frame_bgr)
        self.blurred = self._is_blurred(raw_gray)
        gray = lighting.normalize_lighting(frame_bgr)
        detected = (None if detected_corners is None
                    else np.asarray(detected_corners, np.float32).reshape(4, 2))

        if self.state in (TrackingState.SEARCH, TrackingState.LOST):
            if detected is None:
                self._miss += 1
                if self.state == TrackingState.LOST and self._miss >= self.lost_frames:
                    self.state = TrackingState.SEARCH
                self._prev_gray = gray
                return self.state
            self._set_pose(detected, smooth=False)
            self.state = TrackingState.LOCK
            self._lock_count = 1
            self._lock_ref = detected.copy()
            self._miss = 0
            self._prev_gray = gray
            return self.state

        if self.state == TrackingState.LOCK:
            if detected is None:
                self._miss += 1
                if self._miss >= self.lost_frames:
                    self._drop(TrackingState.SEARCH)
                self._prev_gray = gray
                return self.state
            self._miss = 0
            disp = self._corner_disp(detected, self._lock_ref)
            tol = self.lock_tol * self._diag(detected)
            self._lock_count = self._lock_count + 1 if disp <= tol else 1
            self._lock_ref = detected.copy()
            self._set_pose(detected, smooth=True)
            if self._lock_count >= self.lock_frames:
                self._set_key_frame(gray)
                self._read_count = 0
                self.state = TrackingState.READ
            self._prev_gray = gray
            return self.state

        if self.blurred:
            self.blur_skipped += 1
            self._blur_run += 1
            if self._blur_run > self.max_blur_frames:
                self._drop(TrackingState.LOST)
                return self.state
            # Follow the page through blur when optical flow still agrees, so a short
            # blurry pan does not leave a large jump for the next sharp frame. The
            # frame is never read and overlays still hide after two blurred frames.
            self._track_through_blur(gray)
            self.motion = float("inf")
            return self.state
        self._blur_run = 0
        if self.state == TrackingState.TRACK:
            self.track_frames += 1
        if detected is not None:
            self._check_refresh(gray, detected)
        if not self._track_pose(gray):
            self._drop(TrackingState.LOST)
        self._prev_gray = gray
        if self._cooldown > 0:
            self._cooldown -= 1
        return self.state

    def advance_read(self) -> TrackingState:
        if self.state != TrackingState.READ:
            return self.state
        self._read_count += 1
        if self._read_count >= self.read_frames:
            self.state = TrackingState.TRACK
            self._miss = 0
        return self.state

    def _is_blurred(self, gray: np.ndarray) -> bool:
        corners = self.raw_corners
        if corners is None:
            self._sharp_ref = None
            return is_motion_blurred(gray, self.blur_threshold)
        h, w = gray.shape[:2]
        x0, y0 = np.clip(corners.min(axis=0).astype(int), 0, [w - 1, h - 1])
        x1, y1 = np.clip(corners.max(axis=0).astype(int) + 1, 1, [w, h])
        crop = gray[y0:y1, x0:x1]
        if crop.size < 400:
            return is_motion_blurred(gray, self.blur_threshold)
        self.sharpness = laplacian_variance(crop[::2, ::2])
        if self._sharp_ref is None:
            self._sharp_ref = self.sharpness
            return self.sharpness < self.blur_threshold
        blurred = self.sharpness < self.blur_rel * self._sharp_ref
        self._sharp_ref = max(self.sharpness, 0.97 * self._sharp_ref)
        return blurred

    def _set_pose(self, corners: np.ndarray, smooth: bool) -> None:
        prev = self.raw_corners
        self.raw_corners = corners.astype(np.float32).copy()
        self.motion = 0.0 if prev is None else self._corner_disp(self.raw_corners, prev)
        if smooth and self.corners is not None:
            self._smooth(self.raw_corners, adaptive=False)
        else:
            self.corners = self.raw_corners.copy()
            self.velocity = np.zeros((4, 2), np.float32)

    def _drop(self, state: TrackingState) -> None:
        self.state = state
        self.corners = self.raw_corners = None
        self.velocity = np.zeros((4, 2), np.float32)
        self.reprojection_error = 0.0
        self.inlier_ratio = 0.0
        self._pts = self._key_pts = self._key_corners = None
        self._miss = 0
        self._refresh = False
        self._blur_run = 0
        self._sharp_ref = None

    def _check_refresh(self, gray: np.ndarray, detected: np.ndarray) -> None:
        self._refresh = False
        self._cooldown = self.refresh_cooldown
        check_only, self._check_only = self._check_only, False
        if self.raw_corners is None or check_only:
            return
        disp = self._corner_disp(detected, self.raw_corners)
        if disp <= self.reanchor_frac * self._diag(self.raw_corners):
            self.reanchors += 1
            self.raw_corners = detected.copy()
            self._set_key_frame(self._prev_gray if self._prev_gray is not None else gray)

    def request_detection(self) -> None:
        if self.state == TrackingState.TRACK and not self._refresh:
            self._refresh = True
            self._check_only = True

    def _request_refresh(self) -> None:
        if not self._refresh and self._cooldown == 0 and self.state == TrackingState.TRACK:
            self._refresh = True
            self.refreshes += 1

    def _set_key_frame(self, gray: np.ndarray) -> None:
        corners = self.raw_corners
        h, w = gray.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, np.clip(corners, 0, [w - 1, h - 1]).astype(np.int32), 255)
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=self.max_corners,
                                      qualityLevel=0.01, minDistance=7,
                                      mask=mask, blockSize=7)
        if pts is None or len(pts) < 8:
            pts = self._lattice_points(corners).reshape(-1, 1, 2)
        self._pts = pts.astype(np.float32)
        self._key_pts = self._pts.reshape(-1, 2).copy()
        self._key_corners = corners.copy()
        self._key_count = len(self._key_pts)
        self.inlier_ratio = 1.0

    def _track_pose(self, gray: np.ndarray) -> bool:
        if self._pts is None or self._prev_gray is None or len(self._pts) < 8:
            return False
        if self._prev_gray.shape[:2] != gray.shape[:2]:
            return False

        new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, gray, self._pts, None, **_LK_PARAMS)
        if new_pts is None or status is None:
            return False
        good = status.ravel().astype(bool)
        if int(good.sum()) < 8:
            return False
        key_good = self._key_pts[good]
        new_good = new_pts.reshape(-1, 2)[good]

        H, mask = cv2.findHomography(key_good, new_good, cv2.RANSAC, 3.0)
        if H is None or mask is None:
            return False
        inl = mask.ravel().astype(bool)
        self.points_lost_now = 1.0 - int(inl.sum()) / float(max(len(self._pts), 1))
        if int(inl.sum()) < 8:
            return False
        proj = cv2.perspectiveTransform(key_good[inl].reshape(-1, 1, 2), H).reshape(-1, 2)
        self.reprojection_error = float(np.mean(np.linalg.norm(proj - new_good[inl], axis=1)))
        self._key_pts = key_good[inl].astype(np.float32)
        self._pts = new_good[inl].reshape(-1, 1, 2).astype(np.float32)
        self.inlier_ratio = len(self._key_pts) / float(max(self._key_count, 1))
        if self.reprojection_error > self.max_reproj_err or self.inlier_ratio < self.min_inlier_ratio:
            return False

        raw = cv2.perspectiveTransform(self._key_corners.reshape(-1, 1, 2), H).reshape(-1, 2)
        prev = self.raw_corners
        self.raw_corners = raw.astype(np.float32)
        self.motion = 0.0 if prev is None else self._corner_disp(self.raw_corners, prev)
        self._smooth(self.raw_corners, adaptive=True)

        if self._replenish_wait > 0:
            self._replenish_wait -= 1
        elif (self.inlier_ratio < self.replenish_ratio
              and self.reprojection_error <= 0.5 * self.max_reproj_err):
            self._replenish(gray, H)

        if (self.inlier_ratio < self.refresh_ratio
                or self.reprojection_error > 0.5 * self.max_reproj_err):
            self._request_refresh()
        if len(self._pts) < 20:
            self._set_key_frame(gray)
        return True

    def _track_through_blur(self, gray: np.ndarray) -> None:
        saved = (self._pts, self._key_pts, self._key_count, self.inlier_ratio,
                 self.reprojection_error, self.raw_corners, self.corners, self.velocity,
                 self.points_lost_now, self._replenish_wait, self._refresh)
        wait = self._replenish_wait
        self._replenish_wait = max(wait, 1)  # never seed new points on a blurred frame
        # accept the blurred step only while the points stay healthy: heavy blur
        # makes the flow drift, and keeping drifted points loses the page on the
        # next sharp frame, which would track fine from the last good positions
        if self._track_pose(gray) and self.inlier_ratio >= self.refresh_ratio:
            # keep the points where they now are, but not the pose: a blurred frame
            # biases the estimate, and the next sharp frame recomputes it from the
            # key frame anyway
            self._replenish_wait = wait
            self._prev_gray = gray
            self.raw_corners, self.corners, self.velocity = saved[5], saved[6], saved[7]
            return
        (self._pts, self._key_pts, self._key_count, self.inlier_ratio,
         self.reprojection_error, self.raw_corners, self.corners, self.velocity,
         self.points_lost_now, self._replenish_wait, self._refresh) = saved

    def _replenish(self, gray: np.ndarray, H: np.ndarray) -> None:
        h, w = gray.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, np.clip(self.raw_corners, 0, [w - 1, h - 1]).astype(np.int32), 255)
        if self.exclude_provider is not None:
            excl = self.exclude_provider()
            if excl is not None and excl.shape[:2] == (h, w):
                mask[excl > 0] = 0
        for x, y in self._pts.reshape(-1, 2):
            cv2.circle(mask, (int(x), int(y)), 7, 0, -1)
        room = self.max_corners - len(self._pts)
        if room < 8:
            return
        new = cv2.goodFeaturesToTrack(gray, maxCorners=room, qualityLevel=0.01,
                                      minDistance=7, mask=mask, blockSize=7)
        self._replenish_wait = self.replenish_cooldown
        if new is None or len(new) == 0:
            return
        try:
            key_new = cv2.perspectiveTransform(new.reshape(-1, 1, 2).astype(np.float32),
                                               np.linalg.inv(H)).reshape(-1, 2)
        except np.linalg.LinAlgError:
            return
        self._pts = np.concatenate([self._pts, new.reshape(-1, 1, 2).astype(np.float32)])
        self._key_pts = np.concatenate([self._key_pts, key_new.astype(np.float32)])
        self._key_count = len(self._key_pts)
        self.inlier_ratio = 1.0
        self.replenishes += 1

    def _smooth(self, corners: np.ndarray, adaptive: bool = False) -> None:
        corners = np.asarray(corners, np.float32).reshape(4, 2)
        if self.corners is None:
            self.corners = corners.copy()
            self.velocity = np.zeros((4, 2), np.float32)
            return
        a = self.alpha
        if adaptive:
            a = min(1.0, a + self._corner_disp(corners, self.corners) / 4.0)
        prev = self.corners.copy()
        self.corners = (a * corners + (1.0 - a) * prev).astype(np.float32)
        self.velocity = self.corners - prev

    @staticmethod
    def _lattice_points(corners: np.ndarray, n: int = 5) -> np.ndarray:
        tl, tr, br, bl = corners
        pts = []
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                u, v = i / (n + 1.0), j / (n + 1.0)
                top = tl + u * (tr - tl)
                bot = bl + u * (br - bl)
                pts.append(top + v * (bot - top))
        return np.asarray(pts, np.float32)

    @staticmethod
    def _corner_disp(a: np.ndarray, b: np.ndarray) -> float:
        if a is None or b is None:
            return 1e9
        return float(np.max(np.linalg.norm(a - b, axis=1)))

    def _diag(self, corners: Optional[np.ndarray]) -> float:
        if corners is None:
            return 100.0
        return float(np.linalg.norm(corners[0] - corners[2]))

    def homography(self, warp_w: int, warp_h: int
                   ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if self.corners is None:
            return None, None
        dst = np.array([
            [0, 0],
            [warp_w - 1, 0],
            [warp_w - 1, warp_h - 1],
            [0, warp_h - 1],
        ], dtype=np.float32)
        H = cv2.getPerspectiveTransform(self.corners.astype(np.float32), dst)
        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return None, None
        return H, H_inv

    def warp_grid(self, frame_bgr: np.ndarray, warp_w: int, warp_h: int) -> Optional[np.ndarray]:
        corners = self.raw_corners if self.raw_corners is not None else self.corners
        if corners is None:
            return None
        dst = np.array([[0, 0], [warp_w - 1, 0], [warp_w - 1, warp_h - 1], [0, warp_h - 1]],
                       np.float32)
        H = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
        if H is None:
            return None
        return cv2.warpPerspective(frame_bgr, H, (int(warp_w), int(warp_h)))

    def reprojection_ok(self) -> bool:
        return self.reprojection_error <= self.max_reproj_err


__all__ = ["GridTracker", "TrackingState"]
