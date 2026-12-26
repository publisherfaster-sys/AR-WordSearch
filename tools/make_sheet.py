"""Create a printable word search sheet (PNG + PDF) and its answer key.

    python tools/make_sheet.py --words words.txt --rows 12 --cols 12 --absent TENSOR --out data/sample_sheet

Words that do not fit in the grid (or listed with --absent) are printed in the
word list but not hidden in the grid, which is useful to test that the solver
does not "find" them.
"""
import argparse
import json
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ar_wordsearch.arabic import ARABIC, normalize_word  # noqa: E402
from ar_wordsearch.search import load_words  # noqa: E402
from tools.synth import LETTERS, is_arabic, make_puzzle, render_sheet  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--words", required=True)
    p.add_argument("--rows", type=int, default=12)
    p.add_argument("--cols", type=int, default=12)
    p.add_argument("--font", default="arialbd.ttf")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--absent", nargs="*", default=[], help="words to list but not hide")
    p.add_argument("--lines", action="store_true", help="draw cell lines")
    p.add_argument("--free", action="store_true", help="hide the words on bent paths (B2)")
    p.add_argument("--out", default="sheet", help="output path without extension")
    args = p.parse_args()

    words = load_words(args.words)
    absent = {normalize_word(w.upper()) for w in args.absent}
    absent |= {w for w in words if len(w) > max(args.rows, args.cols)}
    hidden = [w for w in words if w not in absent]
    grid, placed = make_puzzle(args.rows, args.cols, hidden, seed=args.seed, bent=args.free,
                               letters=ARABIC if any(map(is_arabic, words)) else LETTERS)
    image, _ = render_sheet(grid, words, font=args.font, cell=100, lines=args.lines)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pil = Image.fromarray(image[:, :, ::-1])
    pil.save(args.out + ".png")
    pil.save(args.out + ".pdf", resolution=200.0)
    with open(args.out + "_answer.json", "w", encoding="utf-8") as f:
        json.dump({"rows": args.rows, "cols": args.cols, "grid": grid,
                   "words": {w: [list(c) for c in cells] for w, cells in placed.items()},
                   "absent": sorted(absent)}, f, indent=2, ensure_ascii=False)
    print(f"saved {args.out}.png, {args.out}.pdf, {args.out}_answer.json")
    sys.stdout.reconfigure(errors="replace")
    print("\n".join(grid))


if __name__ == "__main__":
    main()
