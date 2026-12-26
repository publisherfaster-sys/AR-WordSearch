"""T2 - grid frame detection, perspective warp, row/column counting, cell map.

Steps:
  1. find_candidates : contours -> convex quadrilaterals (grid frame, paper edge, ...)
  2. analyze_grid    : warp a candidate to a square and test whether it contains
                       regular rows AND columns of ink (projection profiles).
                       The candidate with the strongest periodicity wins, not the
                       largest one, so the paper edge is rejected.
  3. detect_grid     : refine the corners (sub-pixel), count rows/columns at full
                       resolution and return the corners of the cell area.
  4. grid_homography / warp_grid / CellMap : square-cell warp and cell geometry.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class GridLayout:
    """Cell layout inside an analysed quad, in normalised (0..1) coordinates."""
    rows: int
    cols: int
    x0: float        # left edge of the first column
    y0: float        # top edge of the first row
    px: float        # column pitch
    py: float        # row pitch
    score: float     # periodicity strength (min of both axes)


@dataclass
class GridDetection:
    corners: np.ndarray   # (4,2) float32, image coords: TL, TR, BR, BL
    rows: int
    cols: int
    score: float


# --------------------------------------------------------------------------
# Corners
# --------------------------------------------------------------------------
def order_corners(pts):
    """Order 4 points clockwise (as seen in the image) starting at the corner
    closest to the image's top-left. The order is the same whatever the sheet
    rotation is; the true reading direction is decided later (T3 orientation).
    """
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    centre = pts.mean(axis=0)
    angle = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    pts = pts[np.argsort(angle)]              # y points down -> clockwise
    start = int(np.argmin(pts.sum(axis=1)))   # smallest x+y = top-left
    return np.roll(pts, -start, axis=0)


def align_corners(corners, reference):
    """Cyclically shift `corners` so they best match `reference`.

    Returns (shifted corners, shift k, mean distance in pixels).
    """
    best = None
    for k in range(4):
        cand = np.roll(corners, -k, axis=0)
        d = float(np.linalg.norm(cand - reference, axis=1).mean())
        if best is None or d < best[2]:
            best = (cand, k, d)
    return best


# --------------------------------------------------------------------------
# 1. Candidates
# --------------------------------------------------------------------------
def find_candidates(small, cfg):
    """Convex quadrilaterals in the downscaled gray image, largest first."""
    blur = cv2.GaussianBlur(small, (3, 3), 0)
    binary = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, 21, 8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    min_area = cfg.min_quad_area * small.shape[0] * small.shape[1]
    quads = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        quads.append((area, order_corners(approx)))

    quads.sort(key=lambda q: -q[0])
    return [q for _, q in quads[:cfg.max_candidates]]


# --------------------------------------------------------------------------
# 2. Rows / columns from projection profiles
# --------------------------------------------------------------------------
def _line_masks(binary):
    """Long horizontal / vertical strokes: the frame and cell lines (if any).

    Opening with a kernel longer than any letter keeps only lines. The image is
    first thickened across the line direction so slightly slanted lines survive.
    """
    h, w = binary.shape
    fat = cv2.dilate(binary, np.ones((3, 1), np.uint8))
    hmask = cv2.morphologyEx(fat, cv2.MORPH_OPEN, np.ones((1, max(8, w // 4)), np.uint8))
    fat = cv2.dilate(binary, np.ones((1, 3), np.uint8))
    vmask = cv2.morphologyEx(fat, cv2.MORPH_OPEN, np.ones((max(8, h // 4), 1), np.uint8))
    return hmask, vmask


def _fit_lines_axis(line_profile, cfg):
    """Count cells from printed cell lines (profile = line coverage 0..1)."""
    n = len(line_profile)
    on = line_profile > 0.5
    centres, start = [], None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        if not v and start is not None:
            centres.append((start + i - 1) / 2.0 / n)
            start = None
    if start is not None:
        centres.append((start + n - 1) / 2.0 / n)
    inner = [c for c in centres if 0.04 < c < 0.96]
    if len(inner) < cfg.min_cells - 3:
        return None
    pitch = float(np.median(np.diff([0.0] + inner + [1.0])))
    count = int(round(1.0 / pitch))
    if abs(count - 1 - len(inner)) > 2:
        return None
    return count, 0.0, 1.0 / count, 1.0


def _fit_ink_axis(profile, cfg):
    """Count letter columns from the ink profile.

    The profile of a letter grid is periodic: one bump of ink per column.
    We look for the frequency (cells per quad side) with the strongest Fourier
    component; its phase gives the position of the first column, so the grid
    does not have to touch the frame exactly.
    Returns (count, start, pitch, strength) in normalised coordinates.
    """
    n = len(profile)
    total = float(profile.sum())
    if total <= 0:
        return None
    x = (np.arange(n) + 0.5) / n
    freqs = np.arange(cfg.min_cells - 1.5, cfg.max_cells + 2.5, 0.05)
    basis = np.exp(-2j * np.pi * np.outer(freqs, x))
    spectrum = basis @ (profile - profile.mean()) / total
    mag = np.abs(spectrum)

    i = int(np.argmax(mag))
    half = freqs[i] / 2.0                      # prefer the fundamental over its harmonic
    if half >= freqs[0]:
        j = int(np.argmin(np.abs(freqs - half)))
        if mag[j] > 0.7 * mag[i]:
            i = j
    pitch = 1.0 / freqs[i]
    first = ((-np.angle(spectrum[i]) / (2 * np.pi)) % 1.0) * pitch
    centres = np.arange(first, 1.0, pitch)
    if len(centres) < 2:
        return None

    # drop empty columns at both ends (padding between frame and letters)
    edges = np.concatenate([centres - pitch / 2, [centres[-1] + pitch / 2]])
    edges = np.clip(np.round(edges * n).astype(int), 0, n)
    mass = np.array([profile[edges[k]:edges[k + 1]].sum() for k in range(len(centres))])
    keep = mass > 0.3 * np.median(mass)
    lo = 0
    while lo < len(keep) and not keep[lo]:
        lo += 1
    hi = len(keep)
    while hi > lo and not keep[hi - 1]:
        hi -= 1
    if hi - lo < 2:
        return None
    return hi - lo, float(centres[lo] - pitch / 2), float(pitch), float(mag[i])


def analyze_grid(warp, cfg, check_blobs=False):
    """Decide whether a warped quad contains a letter grid and measure it."""
    h, w = warp.shape
    block = max(11, (min(h, w) // 10) | 1)
    blur = cv2.GaussianBlur(warp, (3, 3), 0)
    binary = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, block, 10)
    hmask, vmask = _line_masks(binary)
    lines = cv2.dilate(cv2.bitwise_or(hmask, vmask), np.ones((3, 3), np.uint8))
    ink = cv2.bitwise_and(binary, cv2.bitwise_not(lines))
    m = max(1, int(0.012 * min(h, w)))        # ignore remains of the frame
    ink[:m] = 0
    ink[-m:] = 0
    ink[:, :m] = 0
    ink[:, -m:] = 0

    col_fit = (_fit_lines_axis(vmask.sum(axis=0) / (255.0 * h), cfg)
               or _fit_ink_axis(ink.sum(axis=0, dtype=np.float64), cfg))
    row_fit = (_fit_lines_axis(hmask.sum(axis=1) / (255.0 * w), cfg)
               or _fit_ink_axis(ink.sum(axis=1, dtype=np.float64), cfg))
    if col_fit is None or row_fit is None:
        return None
    cols, x0, px, sx = col_fit
    rows, y0, py, sy = row_fit
    score = min(sx, sy)
    if score < cfg.min_grid_score:
        return None
    if not (cfg.min_cells <= rows <= cfg.max_cells and cfg.min_cells <= cols <= cfg.max_cells):
        return None

    if check_blobs:
        # a letter grid has about one ink blob per cell
        n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        blobs = int(np.sum(stats[1:, cv2.CC_STAT_AREA] >= 4))
        if not (0.55 <= blobs / float(rows * cols) <= cfg.max_blobs):
            return None
    return GridLayout(rows, cols, x0, y0, px, py, score)


# --------------------------------------------------------------------------
# 3. Full detection
# --------------------------------------------------------------------------
def _square(size):
    return np.float32([[0, 0], [size, 0], [size, size], [0, size]])


def _best_candidate(image, cfg):
    """Score every candidate quad of `image`; return (layout, quad) of the best."""
    best = None
    for quad in find_candidates(image, cfg):
        H = cv2.getPerspectiveTransform(quad, _square(cfg.score_size))
        warp = cv2.warpPerspective(image, H, (cfg.score_size, cfg.score_size))
        layout = analyze_grid(warp, cfg)
        if layout is not None and (best is None or layout.score > best[0].score):
            best = (layout, quad)
    return best


def detect_grid(gray, small, cfg):
    """Full detection. `gray` is the full frame, `small` its downscaled copy.

    The candidates are searched on the downscaled copy (fast). If nothing is
    found there - a thin frame line can vanish when the image is shrunk - the
    search is repeated once on the full-resolution frame.
    Returns a GridDetection, or None when the frame contains no grid
    (blank surface, page of text, ...).
    """
    scale = small.shape[1] / float(gray.shape[1])
    best = _best_candidate(small, cfg)
    if best is None and scale < 1.0:
        best = _best_candidate(gray, cfg)
        scale = 1.0
    if best is None:
        return None

    # sub-pixel corner refinement on the full-resolution frame
    quad = (best[1] / scale).astype(np.float32)
    h, w = gray.shape
    quad[:, 0] = np.clip(quad[:, 0], 0, w - 1)
    quad[:, 1] = np.clip(quad[:, 1], 0, h - 1)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.05)
    quad = cv2.cornerSubPix(gray, quad.reshape(-1, 1, 2).copy(), (5, 5), (-1, -1),
                            criteria).reshape(4, 2)

    # count rows / columns again at full resolution
    size = cfg.analysis_size
    H = cv2.getPerspectiveTransform(quad, _square(size))
    warp = cv2.warpPerspective(gray, H, (size, size))
    layout = analyze_grid(warp, cfg, check_blobs=True)
    if layout is None:
        return None

    # corners of the cell area (it may be slightly inside the printed frame)
    x1 = layout.x0 + layout.cols * layout.px
    y1 = layout.y0 + layout.rows * layout.py
    rect = np.float32([[layout.x0, layout.y0], [x1, layout.y0],
                       [x1, y1], [layout.x0, y1]]) * size
    corners = cv2.perspectiveTransform(rect.reshape(1, 4, 2), np.linalg.inv(H))[0]
    return GridDetection(corners.astype(np.float32), layout.rows, layout.cols, layout.score)


# --------------------------------------------------------------------------
# 4. Warp and cell map
# --------------------------------------------------------------------------
def grid_homography(corners, rows, cols, cell):
    """H maps image -> square-cell grid image; H_inv maps grid -> image."""
    dst = np.float32([[0, 0], [cols * cell, 0], [cols * cell, rows * cell], [0, rows * cell]])
    H = cv2.getPerspectiveTransform(np.asarray(corners, np.float32), dst)
    return H, np.linalg.inv(H)


def warp_grid(gray, H, rows, cols, cell):
    return cv2.warpPerspective(gray, H, (cols * cell, rows * cell), flags=cv2.INTER_LINEAR)


def is_valid_quad(corners, min_side=20.0):
    c = np.asarray(corners, np.float32).reshape(4, 1, 2)
    if not cv2.isContourConvex(c):
        return False
    sides = np.linalg.norm(c[:, 0] - np.roll(c[:, 0], -1, axis=0), axis=1)
    return bool(sides.min() >= min_side)


class CellMap:
    """Row/column index, centre and 8 neighbours of every cell."""

    def __init__(self, rows, cols, cell):
        self.rows, self.cols, self.cell = rows, cols, cell
        cs, rs = np.meshgrid(np.arange(cols), np.arange(rows))
        # centres in the warped grid image, shape (rows, cols, 2) as (x, y)
        self.centres_grid = np.stack([(cs + 0.5) * cell, (rs + 0.5) * cell], axis=-1).astype(np.float32)

    def centre(self, r, c):
        return tuple(self.centres_grid[r, c])

    def centres_image(self, H_inv):
        """Cell centres in the camera frame (through the inverse homography)."""
        pts = self.centres_grid.reshape(1, -1, 2)
        return cv2.perspectiveTransform(pts, H_inv).reshape(self.rows, self.cols, 2)

    def neighbours(self, r, c):
        """The (up to) eight neighbouring cells of (r, c)."""
        out = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if (dr or dc) and 0 <= rr < self.rows and 0 <= cc < self.cols:
                    out.append((rr, cc))
        return out
