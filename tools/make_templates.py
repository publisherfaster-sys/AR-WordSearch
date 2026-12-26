"""Generate the letter templates (A..Z in several fonts) used by the reader.

    python tools/make_templates.py

Each letter is drawn with a real font (Pillow) and then shown to the reader the
way the camera would show it: shrunk to a small height, slightly blurred, and
enlarged again like the perspective warp does. This is repeated for three
letter heights (near, medium, far), and every result goes through the SAME
normalisation as the cells read from the camera
(ar_wordsearch.letters.normalize_glyph).

The result is stored in ar_wordsearch/data/templates.npz, so the application
itself needs only OpenCV + NumPy at run time.
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ar_wordsearch.letters import LETTERS, NORM, normalize_glyph, DEFAULT_TEMPLATES  # noqa: E402
from tools.synth import find_font  # noqa: E402

# sans-serif, serif and monospace, regular and bold
FONTS = ["arial.ttf", "arialbd.ttf", "verdana.ttf", "verdanab.ttf", "tahoma.ttf",
         "tahomabd.ttf", "calibri.ttf", "calibrib.ttf", "times.ttf", "timesbd.ttf",
         "cour.ttf", "courbd.ttf", "consola.ttf", "georgia.ttf"]
# used when the fonts above are missing (Linux)
FALLBACK = ["DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf",
            "DejaVuSansMono.ttf", "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf",
            "LiberationSerif-Regular.ttf", "LiberationMono-Regular.ttf"]
HEIGHTS = (30, 16, 11)   # simulated letter heights in camera pixels
BLUR = 0.9               # simulated lens blur (sigma, camera pixels)


def render_letter(ch, font_path, size=96):
    img = Image.new("L", (size * 2, size * 2), 0)
    ImageDraw.Draw(img).text((size, size), ch, fill=255, anchor="mm",
                             font=ImageFont.truetype(font_path, size))
    return (np.array(img) > 127).astype(np.uint8) * 255


def simulate_camera(mask, height):
    """What the reader gets for this letter when it is `height` px tall on camera."""
    ys, xs = np.nonzero(mask)
    crop = cv2.copyMakeBorder(mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1],
                              20, 20, 20, 20, cv2.BORDER_CONSTANT, value=0)
    s = height / float(ys.max() + 1 - ys.min())
    small = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), BLUR)
    up = cv2.resize(small, None, fx=25.0 / height, fy=25.0 / height,
                    interpolation=cv2.INTER_LINEAR)
    return normalize_glyph(up)


def build_templates(font_paths, heights=HEIGHTS):
    """Returns glyphs (fonts*heights, 26, NORM, NORM) and their names."""
    glyphs, names = [], []
    for name, path in font_paths:
        masks = [render_letter(ch, path) for ch in LETTERS]
        for height in heights:
            glyphs.append(np.stack([simulate_camera(m, height) for m in masks]))
            names.append(f"{name}@{height}px")
    return np.stack(glyphs), names


def main():
    paths = []
    for name in FONTS + FALLBACK:
        try:
            paths.append((name, find_font(name)))
        except IOError:
            pass
    if len(paths) < 4:
        sys.exit("at least 4 fonts are required, found: " + ", ".join(n for n, _ in paths))

    glyphs, names = build_templates(paths)
    os.makedirs(os.path.dirname(DEFAULT_TEMPLATES), exist_ok=True)
    np.savez_compressed(DEFAULT_TEMPLATES, glyphs=glyphs, fonts=np.array(names))
    print(f"saved {len(paths)} fonts x {len(HEIGHTS)} sizes x 26 letters -> {DEFAULT_TEMPLATES}")
    print("fonts:", ", ".join(n for n, _ in paths))


if __name__ == "__main__":
    main()
