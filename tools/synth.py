"""Synthetic data for tests and experiments (development tool, needs Pillow).

  make_puzzle   - random word search puzzle with the given words hidden in it
  render_sheet  - the printable page (title, framed letter grid, word list)
  pose_homography / render_scene - the page as a camera would see it:
                  perspective, desk background, lighting, noise, blur, a "hand"

Pillow is only used here to draw text with real fonts. The application itself
(the ar_wordsearch package) uses only OpenCV and NumPy.
"""
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIRS = [r"C:\Windows\Fonts", "/usr/share/fonts", "/usr/local/share/fonts",
             "/Library/Fonts", "/System/Library/Fonts/Supplemental",
             os.path.expanduser("~/.fonts")]
DIRECTIONS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def is_arabic(text):
    return any("\u0600" <= ch <= "\u06ff" for ch in text)


def find_font(name):
    """Locate a font file by name (searching sub-folders too)."""
    if os.path.isfile(name):
        return name
    for base in FONT_DIRS:
        if not os.path.isdir(base):
            continue
        direct = os.path.join(base, name)
        if os.path.isfile(direct):
            return direct
        for root, _, files in os.walk(base):
            for f in files:
                if f.lower() == name.lower():
                    return os.path.join(root, f)
    raise IOError(f"font not found: {name}")


# --------------------------------------------------------------------------
def make_puzzle(rows, cols, words, seed=0, letters=LETTERS, bent=False):
    """Hide the words (any of the 8 directions, or bent paths) and fill the rest randomly.

    Returns (grid as list of strings, {word: [(row, col), ...]}).
    """
    rng = np.random.default_rng(seed)
    grid = [[None] * cols for _ in range(rows)]
    placed = {}
    for word in sorted(words, key=len, reverse=True):
        for _ in range(2000):
            dr, dc = DIRECTIONS[rng.integers(8)]
            r, c = int(rng.integers(rows)), int(rng.integers(cols))
            cells = [(r + dr * i, c + dc * i) for i in range(len(word))]
            if bent:                               # B2: a random walk without repeated cells
                cells = [(r, c)]
                while len(cells) < len(word):
                    y, x = cells[-1]
                    free = [(y + a, x + b) for a, b in DIRECTIONS if 0 <= y + a < rows
                            and 0 <= x + b < cols and (y + a, x + b) not in cells]
                    if not free:
                        break
                    cells.append(free[rng.integers(len(free))])
                if len(cells) < len(word):
                    continue
            er, ec = cells[-1]
            if not (0 <= er < rows and 0 <= ec < cols):
                continue
            if all(grid[y][x] in (None, ch) for (y, x), ch in zip(cells, word)):
                for (y, x), ch in zip(cells, word):
                    grid[y][x] = ch
                placed[word] = cells
                break
        else:
            raise ValueError(f"could not place the word {word}")
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] is None:
                grid[r][c] = letters[rng.integers(len(letters))]
    return ["".join(row) for row in grid], placed


def shape_arabic(text):
    """Joined letter forms in drawing order (Pillow's basic layout does neither)."""
    from ar_wordsearch.arabic import letter_forms
    from tools.make_templates_ar import presentation_forms
    table = presentation_forms()
    words = []
    for word in text.split():
        words.append("".join(table.get((ch, f), ch) for ch, f in zip(word, letter_forms(word)))[::-1])
    return " ".join(reversed(words))


def render_sheet(grid, words=(), font="arialbd.ttf", cell=60, title="WORD SEARCH",
                 lines=False, pad=0.0, frame_px=4, letter_scale=None):
    """Draw the printable page.

    pad: gap between the letters' cell area and the printed frame, in cells.
    Returns (BGR image, corners of the cell area as TL,TR,BR,BL float32).
    """
    if letter_scale is None:       # Arabic letters fill less of the font size than capitals
        letter_scale = 0.85 if is_arabic(grid[0]) else 0.62
    rows, cols = len(grid), len(grid[0])
    gw, gh = cols * cell, rows * cell
    side = int(1.4 * cell)
    top = int(2.4 * cell) if title else side
    list_rows = (len(words) + 1) // 2
    bottom = int((1.6 + 0.6 * list_rows) * cell) if words else side
    W, H = gw + 2 * side, top + gh + bottom
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    path = find_font(font)

    arabic = is_arabic(grid[0])
    if arabic:
        title = title and shape_arabic("ابحث عن الكلمات")
        words = [shape_arabic(w) for w in words]
    if title:
        draw.text((W / 2, top / 2), title, fill=(0, 0, 0), anchor="mm",
                  font=ImageFont.truetype(path, int(0.7 * cell)))
    x0, y0 = side, top
    p = int(round(pad * cell))
    draw.rectangle([x0 - p - frame_px, y0 - p - frame_px,
                    x0 + gw + p + frame_px - 1, y0 + gh + p + frame_px - 1],
                   outline=(0, 0, 0), width=frame_px)
    if lines:
        for c in range(1, cols):
            draw.line([x0 + c * cell, y0, x0 + c * cell, y0 + gh], fill=(0, 0, 0), width=2)
        for r in range(1, rows):
            draw.line([x0, y0 + r * cell, x0 + gw, y0 + r * cell], fill=(0, 0, 0), width=2)
    letter_font = ImageFont.truetype(path, int(letter_scale * cell))
    anchor, base = "mm", 0.0
    if arabic:                     # printed on a common baseline, ink centred in the row
        boxes = [letter_font.getbbox(ch, anchor="ls") for ch in "ابجدسقمني"]
        anchor, base = "ls", -(min(b[1] for b in boxes) + max(b[3] for b in boxes)) / 2.0
    for r in range(rows):
        for c in range(cols):
            x, y = x0 + (c + 0.5) * cell, y0 + (r + 0.5) * cell + base
            if arabic:
                left, _, right, _ = letter_font.getbbox(grid[r][c], anchor="ls")
                x -= (left + right) / 2.0
            draw.text((x, y), grid[r][c], fill=(0, 0, 0), anchor=anchor, font=letter_font)
    if words:
        small = ImageFont.truetype(path, int(0.36 * cell))
        ly = y0 + gh + int(0.7 * cell)
        draw.text((x0, ly), shape_arabic("الكلمات") if arabic else "FIND THESE WORDS", fill=(0, 0, 0), anchor="lm", font=small)
        for i, word in enumerate(words):
            col, row = i // list_rows, i % list_rows
            draw.text((x0 + col * gw // 2, ly + int((row + 1) * 0.55 * cell)), word,
                      fill=(0, 0, 0), anchor="lm", font=small)

    corners = np.float32([[x0, y0], [x0 + gw, y0], [x0 + gw, y0 + gh], [x0, y0 + gh]])
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR), corners


def render_text_page(size=(900, 1200), font="arial.ttf", seed=0):
    """A page of ordinary text: must be rejected by the grid detector."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f = ImageFont.truetype(find_font(font), 30)
    y = 60
    while y < size[1] - 80:
        line = " ".join("".join(LETTERS[rng.integers(26)].lower() for _ in range(rng.integers(2, 10)))
                        for _ in range(9))
        draw.text((60, y), line[:int(rng.integers(35, 52))], fill=(0, 0, 0), font=f)
        y += 46
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------------
def make_background(size=(1280, 720), seed=0):
    """A desk-like textured background."""
    rng = np.random.default_rng(seed)
    w, h = size
    low = cv2.resize(rng.normal(0, 1, (h // 40 + 2, w // 40 + 2)).astype(np.float32), (w, h),
                     interpolation=cv2.INTER_CUBIC)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigmaX=6, sigmaY=0.8)
    tex = 12 * low + 14 * grain + rng.normal(0, 3, (h, w))
    base = np.array([95, 135, 170], np.float32)            # BGR, wood-like
    img = base[None, None, :] + tex[:, :, None] * np.array([0.8, 1.0, 1.1], np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def _rot(yaw, pitch, roll):
    y, p, r = np.deg2rad([yaw, pitch, roll])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def pose_homography(grid_corners, sheet_cell, cell_px=40.0, yaw=0.0, pitch=0.0, roll=0.0,
                    shift=(0.0, 0.0), out_size=(1280, 720), focal=1100.0):
    """Homography sheet pixels -> camera pixels for a pinhole camera.

    cell_px: size of one cell on screen when the sheet faces the camera.
    yaw / pitch: tilt of the sheet (degrees); roll: in-plane rotation.
    The grid centre lands at the image centre + shift.
    """
    centre = np.asarray(grid_corners, np.float64).mean(axis=0)
    R = _rot(yaw, pitch, roll)
    dist = focal * sheet_cell / float(cell_px)
    K = np.array([[focal, 0, out_size[0] / 2 + shift[0]],
                  [0, focal, out_size[1] / 2 + shift[1]], [0, 0, 1.0]])
    T = np.array([[1, 0, -centre[0]], [0, 1, -centre[1]], [0, 0, 1.0]])
    Rt = np.column_stack([R[:, 0], R[:, 1], [0, 0, dist]])
    H = K @ Rt @ T
    return H / H[2, 2]


def draw_hand(img, tip, size=170, angle=-60.0):
    """A skin-coloured hand-like blob whose fingertips are around `tip`."""
    skin, shade = (140, 170, 222), (105, 135, 190)
    a = np.deg2rad(angle)
    u = np.array([np.cos(a), np.sin(a)])            # direction the fingers point from
    v = np.array([-u[1], u[0]])
    tip = np.asarray(tip, np.float64)
    palm = tip + u * size * 1.25
    cv2.ellipse(img, tuple(np.int32(palm)), (int(size * 0.62), int(size * 0.55)), angle, 0, 360, shade, -1, cv2.LINE_AA)
    cv2.ellipse(img, tuple(np.int32(palm)), (int(size * 0.58), int(size * 0.51)), angle, 0, 360, skin, -1, cv2.LINE_AA)
    for k, length in zip((-1.5, -0.5, 0.5, 1.5), (0.80, 1.0, 0.95, 0.72)):
        base = palm + v * k * size * 0.27 - u * size * 0.3
        end = base - u * size * length
        cv2.line(img, tuple(np.int32(base)), tuple(np.int32(end)), shade, int(size * 0.25), cv2.LINE_AA)
        cv2.line(img, tuple(np.int32(base)), tuple(np.int32(end)), skin, int(size * 0.21), cv2.LINE_AA)
    return img


def render_scene(sheet, H, out_size=(1280, 720), background=None, light=0.0, light_angle=0.0,
                 noise=0.0, blur=0, blur_angle=0.0, hand=None, seed=0):
    """Compose one camera frame.

    light: strength of the uneven lighting (0..0.8); noise: Gaussian sigma;
    blur: motion blur length in px; hand: None or dict(tip=(x, y), size, angle).
    """
    from ar_wordsearch.preprocess import add_gaussian_noise, motion_blur, uneven_lighting
    w, h = out_size
    frame = (background if background is not None else make_background(out_size)).copy()
    warped = cv2.warpPerspective(sheet, H, (w, h), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full(sheet.shape[:2], 255, np.uint8), H, (w, h))
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    frame[mask > 0] = warped[mask > 0]
    if hand:
        draw_hand(frame, hand["tip"], hand.get("size", 170), hand.get("angle", -60.0))
    if light > 0:
        frame = uneven_lighting(frame, light, light_angle)
    if blur and blur > 1:
        frame = motion_blur(frame, blur, blur_angle)
    else:
        frame = cv2.GaussianBlur(frame, (3, 3), 0)       # mild lens softness
    if noise > 0:
        frame = add_gaussian_noise(frame, noise, np.random.default_rng(seed))
    return frame


def project_points(points, H):
    pts = np.asarray(points, np.float32).reshape(1, -1, 2)
    return cv2.perspectiveTransform(pts, np.asarray(H, np.float64))[0]
