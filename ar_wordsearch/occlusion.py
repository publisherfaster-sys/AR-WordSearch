"""T4/T5 - which cells are covered by a hand or a pen?

When the grid is read, a small copy of the warped grid is stored as the
reference. In every tracked frame the current warped grid is compared with it
cell by cell using the normalised cross-correlation (NCC). NCC ignores
brightness and contrast changes (shadows, lighting), but drops towards zero
when the letter is no longer visible, i.e. when something covers the cell.
"""
import cv2
import numpy as np


class OcclusionMonitor:
    def __init__(self, cfg):
        self.cfg = cfg
        self.cell = cfg.occl_cell
        self.rows = self.cols = 0
        self.ref = None          # (rows, cols, cell*cell) unit vectors
        self.score = None        # smoothed NCC per cell
        self.covered = None      # (rows, cols) bool

    def _cells(self, gray, corners):
        w, h = self.cols * self.cell, self.rows * self.cell
        dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        H = cv2.getPerspectiveTransform(np.asarray(corners, np.float32), dst)
        warp = cv2.warpPerspective(gray, H, (w, h), flags=cv2.INTER_LINEAR)
        warp = cv2.GaussianBlur(warp, (5, 5), 0)      # tolerate ~1 px of tracking error
        v = warp.reshape(self.rows, self.cell, self.cols, self.cell).transpose(0, 2, 1, 3)
        v = v.reshape(self.rows, self.cols, -1).astype(np.float32)
        v -= v.mean(axis=2, keepdims=True)
        return v / (np.linalg.norm(v, axis=2, keepdims=True) + 1e-3)

    def set_reference(self, gray, corners, rows, cols):
        self.rows, self.cols = rows, cols
        self.ref = self._cells(gray, corners)
        self.score = np.ones((rows, cols), np.float32)
        self.covered = np.zeros((rows, cols), bool)

    def update(self, gray, corners):
        """Returns (covered mask, fraction of covered cells)."""
        ncc = (self._cells(gray, corners) * self.ref).sum(axis=2)
        self.score = 0.5 * self.score + 0.5 * ncc
        # hysteresis: a cell needs clear evidence to change state (no flicker)
        self.covered = np.where(self.covered, self.score < self.cfg.occl_high,
                                self.score < self.cfg.occl_low)
        return self.covered, float(self.covered.mean())
