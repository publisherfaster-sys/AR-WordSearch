"""T4 - tracking the sheet pose between full detections.

Lucas-Kanade optical flow follows feature points on the sheet from frame to
frame; a homography fitted with RANSAC to those points gives the new position
of the four grid corners. Points covered by a hand move differently (or are
lost) and are rejected as outliers, so the pose survives partial occlusion.
"""
from dataclasses import dataclass

import cv2
import numpy as np

# every tracked point remembers where it lies on the sheet, in this square
_UNIT = np.float32([[0, 0], [100, 0], [100, 100], [0, 100]])


@dataclass
class TrackResult:
    ok: bool
    corners: np.ndarray = None     # (4,2) in the tracker's image scale
    inliers: int = 0
    error: float = 0.0             # mean reprojection error of the inliers (px)
    reason: str = ""


class GridTracker:
    def __init__(self, cfg):
        self.cfg = cfg
        self.lk = dict(winSize=(21, 21), maxLevel=3,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        self.prev = None
        self.corners = None
        self.H = None                               # sheet square -> image
        self.pts = np.zeros((0, 1, 2), np.float32)  # current image positions
        self.sheet = np.zeros((0, 1, 2), np.float32)  # same points on the sheet square

    # ------------------------------------------------------------------
    def init(self, gray, corners):
        """Start tracking a grid whose corners are known in this frame."""
        self.prev = gray
        self.pts = np.zeros((0, 1, 2), np.float32)
        self.sheet = np.zeros((0, 1, 2), np.float32)
        self._set_pose(corners)
        self._seed(gray)

    def correct(self, corners):
        """Replace the pose by a fresh full detection (removes accumulated drift)."""
        self._set_pose(corners)
        if len(self.pts):
            self.sheet = cv2.perspectiveTransform(self.pts, np.linalg.inv(self.H))

    def _set_pose(self, corners):
        self.corners = np.asarray(corners, np.float32).reshape(4, 2)
        self.H = cv2.getPerspectiveTransform(_UNIT, self.corners).astype(np.float64)

    def _seed(self, gray):
        """Add new feature points inside the grid quad."""
        want = self.cfg.max_points - len(self.pts)
        if want <= 0:
            return
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.int32(np.round(self.corners)), 255)
        for p in self.pts.reshape(-1, 2):           # keep away from existing points
            cv2.circle(mask, (int(p[0]), int(p[1])), 4, 0, -1)
        new = cv2.goodFeaturesToTrack(gray, maxCorners=want, qualityLevel=0.02,
                                      minDistance=4, mask=mask)
        if new is None:
            return
        new = new.astype(np.float32)
        self.pts = np.concatenate([self.pts, new])
        self.sheet = np.concatenate([self.sheet,
                                     cv2.perspectiveTransform(new, np.linalg.inv(self.H))])

    # ------------------------------------------------------------------
    def update(self, gray):
        """Follow the sheet into a new frame."""
        cfg = self.cfg
        if self.prev is None or len(self.pts) < cfg.min_inliers:
            return TrackResult(False, reason="too few points")
        if self.prev.shape != gray.shape:
            return TrackResult(False, reason="frame size changed")

        nxt, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.pts, None, **self.lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, nxt, None, **self.lk)
        # forward-backward check: a good point returns to where it started
        fb = np.linalg.norm((self.pts - back).reshape(-1, 2), axis=1)
        h, w = gray.shape
        p = nxt.reshape(-1, 2)
        good = ((st1.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0) &
                (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h))
        if int(good.sum()) < cfg.min_inliers:
            return TrackResult(False, reason="points lost")

        sheet, pts = self.sheet[good], nxt[good]
        H, mask = cv2.findHomography(sheet, pts, cv2.RANSAC, cfg.ransac_px)
        if H is None:
            return TrackResult(False, reason="no homography")
        inl = mask.ravel().astype(bool)
        n_inl = int(inl.sum())
        if n_inl < cfg.min_inliers or n_inl < 0.35 * len(self.pts):
            return TrackResult(False, inliers=n_inl, reason="few inliers")

        proj = cv2.perspectiveTransform(sheet[inl], H)
        error = float(np.linalg.norm((proj - pts[inl]).reshape(-1, 2), axis=1).mean())
        corners = cv2.perspectiveTransform(_UNIT.reshape(1, 4, 2), H)[0]
        if error > cfg.max_track_err:
            return TrackResult(False, inliers=n_inl, error=error, reason="reprojection error")
        if not _plausible(corners, w, h):
            return TrackResult(False, inliers=n_inl, error=error, reason="bad quad")

        self.prev = gray
        self.pts, self.sheet = pts[inl], sheet[inl]
        self.H, self.corners = H, corners.astype(np.float32)
        if len(self.pts) < cfg.reseed_below:
            self._seed(gray)
        return TrackResult(True, self.corners.copy(), n_inl, error)


def _plausible(corners, w, h):
    """The quad must stay convex, reasonably large and mostly inside the frame."""
    c = corners.reshape(4, 1, 2).astype(np.float32)
    if not cv2.isContourConvex(c) or cv2.contourArea(c) < 0.004 * w * h:
        return False
    centre = corners.mean(axis=0)
    return -0.1 * w < centre[0] < 1.1 * w and -0.1 * h < centre[1] < 1.1 * h


class PoseSmoother:
    """Removes jitter from the corners without adding lag to real motion.

    Exponential smoothing whose strength depends on the motion: when the
    sheet is still the corners are averaged heavily, when it moves quickly
    the new measurement is taken almost as it is.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.value = None

    def reset(self):
        self.value = None

    def update(self, corners):
        corners = np.asarray(corners, np.float32)
        if self.value is None:
            self.value = corners.copy()
        else:
            motion = float(np.linalg.norm(corners - self.value, axis=1).max())
            alpha = float(np.clip(motion / self.cfg.smooth_px, 0.25, 1.0))
            self.value = (1 - alpha) * self.value + alpha * corners
        return self.value.copy()
