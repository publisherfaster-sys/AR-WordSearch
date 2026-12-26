"""Generate the Arabic templates used by ar_wordsearch/arabic.py (B1).

    python tools/make_templates_ar.py

Stores the BODY of the 28 isolated letters (dots removed) and the whole letters in several fonts and
three simulated distances, and pictures of the joined letter forms that are
used to write Arabic words in the status bar.
"""
import os
import sys
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ar_wordsearch.arabic import ARABIC, DEFAULT_ARABIC_TEMPLATES  # noqa: E402
from tools.make_templates import HEIGHTS, simulate_camera  # noqa: E402
from tools.synth import find_font  # noqa: E402

FONTS = ["arial.ttf", "arialbd.ttf", "tahoma.ttf", "tahomabd.ttf", "times.ttf", "timesbd.ttf",
         "segoeui.ttf", "majalla.ttf", "simpo.ttf", "trado.ttf", "calibri.ttf"]
FALLBACK = ["DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "NotoNaskhArabic-Regular.ttf",
            "NotoSansArabic-Regular.ttf"]
TEXT_FONT = ["tahomabd.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]
TEXT_H, MARGIN = 48, 6


def presentation_forms():
    """{(letter, form index): character} for isolated/initial/medial/final forms."""
    names = {"<isolated>": 0, "<initial>": 1, "<medial>": 2, "<final>": 3}
    table = {}
    for code in range(0xFE70, 0xFEFD):
        parts = unicodedata.decomposition(chr(code)).split()
        if len(parts) == 2 and parts[0] in names and chr(int(parts[1], 16)) in ARABIC:
            table[chr(int(parts[1], 16)), names[parts[0]]] = chr(code)
    return table


def render_letter(ch, font_path, size=96):
    """(body without its dots, whole letter) as 0/255 masks."""
    img = Image.new("L", (size * 3, size * 3), 0)
    ImageDraw.Draw(img).text((size, 2 * size), ch, fill=255, anchor="ls",
                             font=ImageFont.truetype(font_path, size))
    mask = (np.array(img) > 127).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    body = labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    return body.astype(np.uint8) * 255, mask * 255


def main():
    paths = []
    for name in FONTS + FALLBACK:
        try:
            paths.append((name, find_font(name)))
        except IOError:
            pass
    if len(paths) < 4:
        sys.exit("at least 4 Arabic fonts are required")
    glyphs, whole, names = [], [], []
    for name, path in paths:
        bodies, letters = zip(*(render_letter(ch, path) for ch in ARABIC))
        for height in HEIGHTS:
            # `height` is the size of an alef; the other bodies are smaller in proportion
            alef = np.ptp(np.nonzero(bodies[0])[0]) + 1
            for out, masks in ((glyphs, bodies), (whole, letters)):
                sizes = [max(4.0, height * (np.ptp(np.nonzero(m)[0]) + 1) / alef) for m in masks]
                out.append(np.stack([simulate_camera(m, s) for m, s in zip(masks, sizes)]))
            names.append(f"{name}@{height}px")

    forms = presentation_forms()
    font = ImageFont.truetype(next(find_font(f) for f in TEXT_FONT if _exists(f)), 32)
    advance = np.zeros((len(ARABIC), 4), np.int32)
    pictures = np.zeros((len(ARABIC), 4, TEXT_H, 80), np.uint8)
    for i, ch in enumerate(ARABIC):
        for f in range(4):
            glyph = forms.get((ch, f)) or forms[ch, 3 if f == 2 else 0]
            advance[i, f] = int(round(font.getlength(glyph)))
            img = Image.new("L", (80, TEXT_H), 0)
            ImageDraw.Draw(img).text((MARGIN, 0.68 * TEXT_H), glyph, fill=255, anchor="ls", font=font)
            pictures[i, f] = np.array(img)
    np.savez_compressed(DEFAULT_ARABIC_TEMPLATES, glyphs=np.stack(glyphs), whole=np.stack(whole), fonts=np.array(names),
                        text=pictures, advance=advance, margin=MARGIN)
    print(f"saved {len(paths)} fonts x {len(HEIGHTS)} sizes x 28 letters -> {DEFAULT_ARABIC_TEMPLATES}")


def _exists(name):
    try:
        return bool(find_font(name))
    except IOError:
        return False


if __name__ == "__main__":
    main()
