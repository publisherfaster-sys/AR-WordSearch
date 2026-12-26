"""T3 - letter reader based on Template Matching (no ML, no OCR engine).

For every cell:
  1. the letter is separated from the paper with Connected Components,
  2. its size and position are normalised (longest side = 24 px, centred in a
     32x32 image, aspect ratio pulled towards a square so that wide and narrow
     fonts look alike),
  3. it is compared with templates of A..Z rendered in several fonts using the
     normalised cross-correlation (exactly the TM_CCOEFF_NORMED score of
     cv2.matchTemplate for two images of the same size),
  4. optionally a second feature - the number of holes - penalises letters
     that have fewer holes than the glyph shows (a shape with a hole cannot be
     a C or a U). It is measured in experiments/exp_reader.py and is switched
     off by default (Config.hole_penalty = 0) because it did not improve on
     template matching alone.
The reader returns the best letter, a confidence score and the best three
candidates of each cell.
"""
import os
from dataclasses import dataclass

import cv2
import numpy as np

from .preprocess import binarize, normalize_background

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NORM = 32      # side of the normalised glyph image
BOX = 24       # the glyph's longest side inside it
UNKNOWN = "?"
CORE_LEVEL = 0.5   # glyph outline = pixels at least this dark relative to its ink

# second feature: number of enclosed holes of each capital letter
_HOLES = {"A": 1, "B": 2, "D": 1, "O": 1, "P": 1, "Q": 1, "R": 1}
EXPECTED_HOLES = np.array([_HOLES.get(ch, 0) for ch in LETTERS], np.float32)

DEFAULT_TEMPLATES = os.path.join(os.path.dirname(__file__), "data", "templates.npz")


def glyph_core(ink):
    """Pixels that are at least half as dark as the glyph's own ink level.

    Using the glyph's own level (not a global threshold) keeps thin, blurred
    strokes and gives the same outline for sharp and for blurred letters.
    Returns (core mask, ink level).
    """
    values = ink[ink > 0]
    if values.size == 0:
        return np.zeros(ink.shape, bool), 0.0
    peak = float(np.percentile(values, 90))
    return ink >= CORE_LEVEL * peak, peak


def normalize_glyph(ink):
    """Turn a glyph (uint8, paper = 0, ink > 0, may be soft/gray) into a
    centred NORM x NORM image.

    The aspect ratio r = short side / long side is mapped to sqrt(sin(pi/2*r)):
    ordinary letters become almost square, which removes the width differences
    between fonts, while a thin letter such as 'I' stays clearly thin.
    """
    out = np.zeros((NORM, NORM), np.uint8)
    core, peak = glyph_core(ink)
    if peak <= 0:
        return out
    ys, xs = np.nonzero(core)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    crop = np.clip(ink[y0:y1, x0:x1].astype(np.float32) / peak, 0.0, 1.0)
    h, w = crop.shape
    ratio = float(np.sqrt(np.sin(np.pi / 2 * min(w, h) / max(w, h))))
    short = max(2, int(round(BOX * ratio)))
    nw, nh = (BOX, short) if w >= h else (short, BOX)
    interp = cv2.INTER_AREA if (nw < w and nh < h) else cv2.INTER_LINEAR
    small = cv2.resize(crop, (nw, nh), interpolation=interp)
    ox, oy = (NORM - nw) // 2, (NORM - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = np.clip(small * 255.0, 0, 255).astype(np.uint8)
    return out


def count_holes(glyph, level=0.65):
    """Number of background regions completely enclosed by a normalised glyph.

    A strict ink level is used so that blur closing a gap (the ends of an 'S',
    the serifs of an 'E') does not create a false hole.
    """
    mask = cv2.copyMakeBorder((glyph >= level * 255).astype(np.uint8), 1, 1, 1, 1,
                              cv2.BORDER_CONSTANT, value=0)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0
    holes = 0
    for contour, info in zip(contours, hierarchy[0]):
        if info[3] >= 0 and cv2.contourArea(contour) >= 4:   # has a parent = hole
            holes += 1
    return holes


def _unit_rows(a):
    """Zero-mean, unit-length rows: the dot product of two rows is their NCC."""
    a = a.astype(np.float32)
    a = a - a.mean(axis=1, keepdims=True)
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)


@dataclass
class Reading:
    """Result of reading a grid."""
    letters: np.ndarray       # (rows, cols) of 1-char strings, '?' = no glyph
    conf: np.ndarray          # (rows, cols) score of the best letter
    cands: np.ndarray         # (rows, cols, 3) best three letters
    cand_scores: np.ndarray   # (rows, cols, 3) their scores

    def rows_as_text(self):
        return ["".join(row) for row in self.letters]


def reading_from_scores(scores, present, alphabet=LETTERS):
    """Turn per-cell score vectors (rows, cols, len(alphabet)) into a Reading."""
    order = np.argsort(-scores, axis=-1)[..., :3]
    cand_scores = np.take_along_axis(scores, order, axis=-1)
    cands = np.array(list(alphabet))[order]
    letters = cands[..., 0].copy()
    conf = cand_scores[..., 0].copy()
    letters[~present] = UNKNOWN
    conf[~present] = 0.0
    return Reading(letters, conf, cands, cand_scores)


class LetterReader:
    alphabet = LETTERS

    def __init__(self, templates_path=None, cfg=None, use_holes=True):
        from .config import Config
        self.cfg = cfg or Config()
        self.use_holes = use_holes
        path = templates_path or DEFAULT_TEMPLATES
        if not os.path.exists(path):
            raise IOError(f"templates file not found: {path} "
                          f"(run: python tools/make_templates.py)")
        data = np.load(path)
        self.glyphs = data["glyphs"]                       # (fonts, 26, NORM, NORM)
        self.fonts = [str(f) for f in data["fonts"]]
        self.n_fonts = self.glyphs.shape[0]            # font x blur variants
        self.T = _unit_rows(self.glyphs.reshape(-1, NORM * NORM))   # (fonts*26, 1024)

    # ------------------------------------------------------------------
    def segment(self, warped, rows, cols, cell, min_area=0.006, reach=0.42):
        """Connected Components of the ink, assigned to the cells.

        min_area is relative to the cell area, reach is the largest distance
        from the cell centre in cells.
        Returns ink, labels, stats and {(row, col): [(area, component), ...]}.
        """
        # paper -> 0, ink -> bright, independent of shadows and gradients
        ink = 255 - normalize_background(warped, cell // 2)
        if self.cfg.binarize == "bgnorm":
            otsu, _ = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            # generous threshold: strokes stay connected, outline is refined later
            binary = ((ink > max(22.0, self.cfg.seg_level * otsu)) * 255).astype(np.uint8)
        else:
            binary = binarize(warped, self.cfg.binarize, block=cell + 1)

        # printed cell lines / frame remains: long strokes, removed before labelling
        k = 2 * cell
        fat = cv2.dilate(binary, np.ones((3, 1), np.uint8))
        lines = cv2.morphologyEx(fat, cv2.MORPH_OPEN, np.ones((1, k), np.uint8))
        fat = cv2.dilate(binary, np.ones((1, 3), np.uint8))
        lines |= cv2.morphologyEx(fat, cv2.MORPH_OPEN, np.ones((k, 1), np.uint8))
        if lines.any():
            binary[cv2.dilate(lines, np.ones((3, 3), np.uint8)) > 0] = 0

        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        per_cell = {}
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < min_area * cell * cell or w > 0.98 * cell or h > 0.98 * cell:
                continue                       # noise speck / occluder / merged blob
            cx, cy = x + w / 2.0, y + h / 2.0
            r, c = int(cy // cell), int(cx // cell)
            if not (0 <= r < rows and 0 <= c < cols):
                continue
            # the letter sits around the cell centre
            if abs(cx - (c + 0.5) * cell) > reach * cell or abs(cy - (r + 0.5) * cell) > reach * cell:
                continue
            per_cell.setdefault((r, c), []).append((int(area), i))
        return ink, labels, stats, per_cell

    def extract(self, warped, rows, cols, cell):
        """Separate the letter of every cell.

        Returns glyphs (rows, cols, NORM, NORM) uint8, present (rows, cols) bool
        and holes (rows, cols) int.
        """
        ink, labels, stats, per_cell = self.segment(warped, rows, cols, cell)
        glyphs = np.zeros((rows, cols, NORM, NORM), np.uint8)
        present = np.zeros((rows, cols), bool)
        holes = np.zeros((rows, cols), np.int32)
        for (r, c), comps in per_cell.items():
            biggest, main = max(comps)
            if max(stats[main, cv2.CC_STAT_WIDTH], stats[main, cv2.CC_STAT_HEIGHT]) < 0.22 * cell:
                continue                       # too small to be a letter
            ids = [i for area, i in comps if area >= 0.15 * biggest]   # broken strokes
            x0 = min(stats[i, cv2.CC_STAT_LEFT] for i in ids)
            y0 = min(stats[i, cv2.CC_STAT_TOP] for i in ids)
            x1 = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in ids)
            y1 = max(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in ids)
            member = np.isin(labels[y0:y1, x0:x1], ids)
            soft = np.where(member, ink[y0:y1, x0:x1], 0).astype(np.uint8)
            glyphs[r, c] = normalize_glyph(soft)
            holes[r, c] = count_holes(glyphs[r, c])
            present[r, c] = True
        return glyphs, present, holes

    @staticmethod
    def rotate(glyphs, present, holes, k):
        """The result of extract() for the grid turned by k quarter turns."""
        return (np.rot90(np.rot90(glyphs, k, axes=(0, 1)), k, axes=(2, 3)),
                np.rot90(present, k), np.rot90(holes, k))

    # ------------------------------------------------------------------
    def score(self, glyphs, holes=None):
        """Template matching scores, shape (..., 26), for glyphs (..., NORM, NORM)."""
        lead = glyphs.shape[:-2]
        X = _unit_rows(glyphs.reshape(-1, NORM * NORM))
        ncc = X @ self.T.T                                        # all templates at once
        scores = ncc.reshape(-1, self.n_fonts, 26).max(axis=1)    # best font per letter
        if self.use_holes and holes is not None and self.cfg.hole_penalty > 0:
            # A hole that is seen is reliable evidence; a hole that is NOT seen is
            # not (blur fills small holes). So only letters with fewer holes than
            # the glyph shows are penalised.
            extra = holes.reshape(-1, 1).astype(np.float32) - EXPECTED_HOLES[None, :]
            scores = scores - self.cfg.hole_penalty * np.clip(extra, 0.0, 2.0)
        return scores.reshape(*lead, 26)

    def read(self, warped, rows, cols, cell):
        """Read a warped grid image in its current orientation."""
        glyphs, present, holes = self.extract(warped, rows, cols, cell)
        return reading_from_scores(self.score(glyphs, holes), present)
