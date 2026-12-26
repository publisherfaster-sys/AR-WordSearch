"""B1 - Arabic letters: a two-step reader (body first, then dots).

Many Arabic letters share one body and differ only by their dots, so a single
template per letter is not enough. For every cell:
  1. Connected Components separate the biggest component (the body) from the
     small ones (the dots),
  2. step one: the body is compared with body templates (NCC, as in
     letters.py) and every FAMILY of letters gets a score,
  3. step two: the number of dots and their position relative to the body
     decide between the members of the family.
The rules of step two are written by hand (tables below); nothing is trained.
"""
import os

import cv2
import numpy as np

from .letters import NORM, LetterReader, normalize_glyph, _unit_rows

ARABIC = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"          # 28 letters
# Letters with the same isolated body. noon and yeh are close to beh only in
# their joined forms; isolated, their bowls differ, so they get own templates.
FAMILIES = ["ا", "بتث", "جحخ", "دذ", "رز", "سش", "صض", "طظ", "عغ", "ف", "ق", "ك", "ل", "م",
            "ن", "ه", "و", "ي"]
FAMILY_OF = np.array([next(i for i, f in enumerate(FAMILIES) if ch in f) for ch in ARABIC])

DOTS = {"ب": 1, "ت": 2, "ث": 3, "ج": 1, "خ": 1, "ذ": 1, "ز": 1, "ش": 3, "ض": 1, "ظ": 1,
        "غ": 1, "ف": 1, "ق": 2, "ن": 1, "ي": 2}
EXPECTED_DOTS = np.array([DOTS.get(ch, 0) for ch in ARABIC])
# allowed height of the dots: (dot centre - body centre) / body size, + = below
_ZONES = {"ب": (0.15, 1.0), "ي": (0.25, 1.0), "ج": (-0.15, 0.4), "ظ": (-0.45, 0.15),
          "خ": (-1.2, -0.35), "ن": (-1.2, 0.05)}
ZONES = np.array([_ZONES.get(ch, (-1.3, -0.08)) for ch in ARABIC])
KAF = ARABIC.index("ك")                 # its small inner mark is not a dot

# Whether there are dots is reliable; whether two joined dots are 2 or 3 is less so.
NO_DOTS = 0.12           # the letter needs dots and none are seen: blur can hide them
EXTRA_DOTS = 0.20        # the letter has no dots but some are seen: blur does not create dots
COUNT_STEP = 0.07        # per dot of difference when both have dots
WRONG_PLACE = 0.20       # dots on the wrong side of the body
JOINED = 0.02            # dots melted into the body: compared with whole-letter templates

DEFAULT_ARABIC_TEMPLATES = os.path.join(os.path.dirname(__file__), "data", "templates_ar.npz")

_SAME = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ئ": "ي", "ؤ": "و",
                       "ة": "ه", "ـ": None})


def is_arabic(text):
    return any("\u0600" <= ch <= "\u06ff" for ch in text)


def normalize_word(word):
    """Write a word with the 28 letters of the grid: no vowels, no hamza carriers."""
    word = "".join(ch for ch in word if not "\u064b" <= ch <= "\u0652")
    return word.translate(_SAME)


# --------------------------------------------------------------------------
# Body / dots
# --------------------------------------------------------------------------
def count_dots(masks, body_size):
    """Number of dots (0-3) from the components that are not the body.

    Print and blur often join neighbouring dots, so counting components is not
    enough: a long blob is two joined dots, and a blob that is big in both
    directions but not completely filled is the triangle of three dots.
    """
    if not masks:
        return 0
    total = 0
    for mask in masks:
        pts = cv2.findNonZero(mask.astype(np.uint8))
        (_, (a, b), _) = cv2.minAreaRect(pts)
        long_side, short_side = max(a, b) + 1.0, min(a, b) + 1.0      # pixel centres -> size
        fill = len(pts) / (long_side * short_side)
        if long_side / short_side >= 1.4:
            total += 2
        elif short_side > 0.24 * body_size and fill < 0.72:
            total += 3
        else:
            total += 1
    return min(total, 3)


def separate(ink, level, peak):
    """Components of one letter, thresholded at `level` x its own ink (peak).

    The global threshold is generous so that thin strokes survive, but it joins
    a dot with the body when only a few pixels lie between them. The letter's
    own ink level gives a strict threshold that still suits thin fonts.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats((ink >= level * peak).astype(np.uint8),
                                                           connectivity=8)
    return [(int(stats[i, 4]), i, *(int(v) for v in stats[i, :4])) for i in range(1, n)], labels


def split_letter(comps):
    """comps: list of (area, component id, x, y, w, h) of one cell.

    Returns (body, dots): the biggest component, and the components that are
    big enough (relative to the body) to be dots.
    """
    body = max(comps)
    size = max(body[4], body[5])
    dots = [c for c in comps if c is not body and max(c[4], c[5]) >= 0.06 * size
            and c[0] >= 0.003 * size * size]
    return body, dots


def assign_dots(per_cell, stats):
    """Give every small component to the nearest body instead of to its cell.

    The dots of a letter with a deep tail (yeh) can lie in the cell below, and
    a high dot (noon, khah) in the cell above.
    """
    bodies = {cell: max(found)[1] for cell, found in per_cell.items()}
    out = {cell: [(int(stats[i, 4]), i)] for cell, i in bodies.items()}
    for (r, c), found in per_cell.items():
        for area, i in found:
            if i == bodies[r, c]:
                continue
            x, y, w, h = stats[i, :4]
            best = None
            for near in [(r, c), (r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]:
                if near not in bodies or stats[bodies[near], 4] < 1.5 * area:
                    continue
                bx, by, bw, bh = stats[bodies[near], :4]
                gap = np.hypot(max(bx - x - w, x - bx - bw, 0), max(by - y - h, y - by - bh, 0))
                if best is None or gap < best[0]:
                    best = (gap, near)
            if best is not None:
                out[best[1]].append((area, i))
    return out


def measure_letter(ink, comps, labels):
    """Normalised body and (dot count, dx, dy) of one separated letter."""
    body, dots = split_letter(comps)
    _, i, x, y, w, h = body
    size = max(w, h)
    soft = ink
    if len(comps) > 1:                     # keep the soft edge of the body, drop the dots
        near = cv2.dilate((labels == i).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        soft = np.where(near & ((labels == i) | (labels == 0)), ink, 0).astype(np.uint8)
    if not dots:
        return normalize_glyph(soft), (0, 0, 0)
    x0, y0 = min(d[2] for d in dots), min(d[3] for d in dots)
    x1, y1 = max(d[2] + d[4] for d in dots), max(d[3] + d[5] for d in dots)
    masks = [labels[d[3]:d[3] + d[5], d[2]:d[2] + d[4]] == d[1] for d in dots]
    return normalize_glyph(soft), (count_dots(masks, size), ((x0 + x1) / 2 - (x + w / 2)) / size,
                                   ((y0 + y1) / 2 - (y + h / 2)) / size)


class ArabicReader(LetterReader):
    """Same interface as LetterReader, so the pipeline does not change.

    The third array returned by extract() ("features") holds for every cell:
    number of dots, and dx, dy of the dots relative to the body.
    """
    alphabet = ARABIC

    def __init__(self, templates_path=None, cfg=None):
        from .config import Config
        self.cfg = cfg or Config()
        path = templates_path or DEFAULT_ARABIC_TEMPLATES
        if not os.path.exists(path):
            raise IOError(f"templates file not found: {path} "
                          f"(run: python tools/make_templates_ar.py)")
        data = np.load(path)
        self.glyphs = data["glyphs"]                          # (fonts, 28, NORM, NORM) bodies
        self.fonts = [str(f) for f in data["fonts"]]
        self.n_fonts = self.glyphs.shape[0]
        self.T = _unit_rows(self.glyphs.reshape(-1, NORM * NORM))
        self.dotted = np.flatnonzero(EXPECTED_DOTS > 0)       # letters that can melt together
        self.W = _unit_rows(data["whole"][:, self.dotted].reshape(-1, NORM * NORM))

    def extract(self, warped, rows, cols, cell):
        """Body, dots and dot position of every cell.

        No single threshold suits every font: a strict one breaks thin strokes,
        a generous one joins the dots with the body. So every letter is
        separated at a few levels, and the level whose body and dots agree best
        with some letter is kept (the best of the 4 rotations: the sheet's
        orientation is not known yet).
        """
        ink, labels, stats, per_cell = self.segment(warped, rows, cols, cell,
                                                    min_area=0.0012, reach=0.5)
        glyphs = np.zeros((rows, cols, NORM, NORM), np.uint8)
        present = np.zeros((rows, cols), bool)
        features = np.zeros((rows, cols, 3), np.float32)
        where, bodies, dots = [], [], []
        for (r, c), found in assign_dots(per_cell, stats).items():
            ids = [i for _, i in found]
            bx, by = stats[ids, 0].min(), stats[ids, 1].min()
            ex, ey = (stats[ids, 0] + stats[ids, 2]).max(), (stats[ids, 1] + stats[ids, 3]).max()
            own = np.where(np.isin(labels[by:ey, bx:ex], ids), ink[by:ey, bx:ex], 0).astype(np.uint8)
            if max(own.shape) < 0.18 * cell:
                continue                                      # too small to be a letter
            values = own[own > 0]
            k = int(0.9 * (values.size - 1))
            peak = float(np.partition(values, k)[k])          # 90th percentile, robust maximum
            seen = set()
            for level in self.cfg.dot_levels:
                comps, local = separate(own, level, peak)
                if len(comps) in seen:
                    continue              # same pieces as at a lower level: nothing new
                seen.add(len(comps))
                glyph, feature = measure_letter(own, comps, local)
                where.append((r, c))
                bodies.append(glyph)
                dots.append(feature)
        if not where:
            return glyphs, present, features

        # (letters x levels) as a one-row grid, scored in the 4 rotations
        stack, table = np.stack(bodies), np.float32(dots)
        quality = np.full(len(where), -1.0)
        for _ in range(4):
            quality = np.maximum(quality, self.score(stack, table).max(axis=1))
            stack = np.rot90(stack, 1, axes=(1, 2))
            table = np.column_stack([table[:, 0], table[:, 2], -table[:, 1]])
        best = {}
        for j, cell_id in enumerate(where):
            if cell_id not in best or quality[j] > quality[best[cell_id]]:
                best[cell_id] = j
        for cell_id, j in best.items():
            glyphs[cell_id], features[cell_id], present[cell_id] = bodies[j], dots[j], True
        return glyphs, present, features

    @staticmethod
    def rotate(glyphs, present, features, k):
        """Also turns the dot positions: 'above' becomes 'left' after 90 degrees."""
        glyphs, present, _ = LetterReader.rotate(glyphs, present, present, k)
        features = np.rot90(features, k).copy()
        for _ in range(k % 4):
            features[..., 1], features[..., 2] = features[..., 2].copy(), -features[..., 1]
        return glyphs, present, features

    def family_scores(self, glyphs):
        """Step one: NCC of the body with the templates, best one per family."""
        X = _unit_rows(glyphs.reshape(-1, NORM * NORM))
        letters = (X @ self.T.T).reshape(-1, self.n_fonts, len(ARABIC)).max(axis=1)
        return np.stack([letters[:, FAMILY_OF == f].max(axis=1) for f in range(len(FAMILIES))], axis=1)

    @staticmethod
    def dot_penalty(features):
        """Step two: how badly the seen dots disagree with every letter."""
        n = features[:, 0:1]
        dy = features[:, 2:3]
        n = np.where((dy > 0.25) & (n > 2), 2, n)      # no letter has three dots below
        penalty = COUNT_STEP * np.abs(n - EXPECTED_DOTS[None, :])
        penalty = np.where((n == 0) & (EXPECTED_DOTS > 0), NO_DOTS, penalty)
        penalty = np.where((n > 0) & (EXPECTED_DOTS == 0), EXTRA_DOTS, penalty)
        outside = (dy < ZONES[:, 0]) | (dy > ZONES[:, 1])
        penalty = penalty + np.where((n > 0) & (EXPECTED_DOTS > 0) & outside, WRONG_PLACE, 0.0)
        inner_mark = (n[:, 0] > 0) & (np.abs(dy[:, 0]) < 0.25)
        penalty[:, KAF] = np.where(inner_mark, 0.0, np.where(n[:, 0] > 0, WRONG_PLACE, NO_DOTS))
        return penalty.astype(np.float32)

    def score(self, glyphs, features=None):
        lead = glyphs.shape[:-2]
        scores = self.family_scores(glyphs)[:, FAMILY_OF]
        if features is not None:
            features = features.reshape(-1, 3)
            scores = scores - self.dot_penalty(features)
            # one single blob: it may be a letter whose dots touch its body
            single = features[:, 0] == 0
            if single.any():
                X = _unit_rows(glyphs.reshape(-1, NORM * NORM)[single])
                whole = (X @ self.W.T).reshape(len(X), self.n_fonts, -1).max(axis=1) - JOINED
                rows = np.flatnonzero(single)[:, None]
                scores[rows, self.dotted] = np.maximum(scores[rows, self.dotted], whole)
        return scores.reshape(*lead, len(ARABIC))


# --------------------------------------------------------------------------
# Arabic text on the video (cv2.putText draws only Latin letters)
# --------------------------------------------------------------------------
_NOT_JOINED_AFTER = set("ادذرزو")       # these never connect to the next letter
_atlas = None


def letter_forms(word):
    """0 isolated, 1 initial, 2 medial, 3 final form of every letter."""
    forms = []
    for i, ch in enumerate(word):
        before = i > 0 and word[i - 1] not in _NOT_JOINED_AFTER
        after = i + 1 < len(word) and ch not in _NOT_JOINED_AFTER
        forms.append({(False, False): 0, (False, True): 1, (True, True): 2, (True, False): 3}[before, after])
    return forms


def text_mask(word, height):
    """Coverage image (0..255) of an Arabic word, written right to left from
    letter pictures stored in the templates file."""
    global _atlas
    if _atlas is None:
        data = np.load(DEFAULT_ARABIC_TEMPLATES)
        _atlas = data["text"], data["advance"], int(data["margin"])
    pictures, advance, margin = _atlas
    known = [(ARABIC.index(ch), f) for ch, f in zip(word, letter_forms(word)) if ch in ARABIC]
    width = sum(int(advance[i, f]) for i, f in known)
    h = pictures.shape[2]
    out = np.zeros((h, width + 2 * margin), np.uint8)
    x = width + margin
    for i, f in known:
        a = int(advance[i, f])
        x -= a
        part = pictures[i, f][:, :a + 2 * margin]
        out[:, x - margin:x + a + margin] = np.maximum(out[:, x - margin:x + a + margin], part)
    s = height / float(h)
    return cv2.resize(out, (max(1, int(round(out.shape[1] * s))), height), interpolation=cv2.INTER_AREA)


def draw_text(frame, word, org, height, colour):
    """Write a word with its left end and baseline at `org`, like cv2.putText."""
    mask = text_mask(word, height)
    x, y = int(org[0]), int(org[1] - 0.68 * height)
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + mask.shape[1], frame.shape[1]), min(y + mask.shape[0], frame.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    a = mask[y0 - y:y1 - y, x0 - x:x1 - x, None].astype(np.float32) / 255.0
    roi = frame[y0:y1, x0:x1]
    frame[y0:y1, x0:x1] = (roi * (1 - a) + np.float32(colour) * a).astype(np.uint8)
