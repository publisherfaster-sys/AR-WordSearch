"""B1 experiment (synthetic frames): the Arabic reader, compared with A-Z.

    python experiments/exp_arabic.py

  * confusion matrix, most confused pairs, how many errors are caused by dots
  * accuracy per cell size for Arabic and English under the same conditions,
    and the smallest cell at which the dots are still counted correctly
"""
import collections
import multiprocessing
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import WORDS, Config, LetterReader, read_frame, save_csv, save_json  # noqa: E402
from ar_wordsearch.arabic import ARABIC, EXPECTED_DOTS, FAMILY_OF, KAF, ArabicReader  # noqa: E402
from ar_wordsearch.config import arabic_config  # noqa: E402
from tools import synth  # noqa: E402

AR_WORDS = ["كاميرا", "صوره", "مرشح", "حافه", "زاويه", "ضباب", "شبكه", "تتبع"]
AR_FONTS = ["arialbd.ttf", "tahomabd.ttf", "times.ttf", "simpo.ttf", "arial.ttf"]
AR_HELD_OUT = ["DUBAI-REGULAR.TTF", "DUBAI-BOLD.TTF", "cour.ttf", "andlso.ttf"]   # not in the templates
EN_FONTS = ["arialbd.ttf", "verdanab.ttf", "timesbd.ttf", "trebucbd.ttf", "segoeuib.ttf"]
SIZES = (22, 26, 30, 34, 38, 44, 50, 56)


def run(reader, cfg, words, alphabet, fonts, size, n, seed):
    """Read n random scenes; returns arrays (true, read, dots seen, font index, in top 3?, cell size) and misses."""
    out, missed = [], 0
    for i in range(n):
        rng = np.random.default_rng(seed + i)
        font = fonts[i % len(fonts)]
        side = min(12, int(640 // size))                      # keep the grid inside the frame
        grid, _ = synth.make_puzzle(side, side, [w for w in words if len(w) <= side],
                                    seed=seed + i, letters=alphabet)
        sheet, corners = synth.render_sheet(grid, words, font=font)
        H = synth.pose_homography(corners, 60, cell_px=size, yaw=float(rng.uniform(-20, 20)),
                                  pitch=float(rng.uniform(-20, 20)), roll=float(rng.uniform(-180, 180)))
        frame = synth.render_scene(sheet, H, light=0.3, light_angle=float(rng.uniform(0, 360)),
                                   noise=3, seed=i)
        res = read_frame(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), grid, cfg, reader)
        if res is None or res["glyphs"] is None:
            missed += 1
            continue
        dots = res["holes"][:, 0] if res["holes"].ndim == 2 else res["holes"]
        out.append(np.column_stack([res["truth"], res["scores"].argmax(1), dots,
                                    np.full(len(dots), i % len(fonts)),
                                    (np.argsort(-res["scores"], 1)[:, :3] == res["truth"][:, None]).any(1)]))
    return (np.concatenate(out).astype(int) if out else np.zeros((0, 5), int)), missed


def pct(x):
    return round(100 * float(np.mean(x)), 2) if len(x) else None


def one_size(args):
    size, n = args
    cv2.setNumThreads(1)
    ar_cfg, en_cfg = arabic_config(Config()), Config()
    a = run(ArabicReader(cfg=ar_cfg), ar_cfg, AR_WORDS, ARABIC, AR_FONTS + AR_HELD_OUT, size, n, 100 * size)
    e = run(LetterReader(cfg=en_cfg), en_cfg, WORDS, synth.LETTERS, EN_FONTS, size, n, 100 * size)
    return a + e


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 18
    table, everything = [], []
    with multiprocessing.Pool(4) as pool:
        measured = pool.map(one_size, [(s, n) for s in SIZES], chunksize=1)
    for size, (a, miss_a, e, miss_e) in zip(SIZES, measured):
        dotted = a[(a[:, 0] != KAF)]
        table.append([size, pct(a[:, 0] == a[:, 1]), pct(dotted[:, 2] == EXPECTED_DOTS[dotted[:, 0]]),
                      miss_a, pct(e[:, 0] == e[:, 1]), miss_e])
        print("cell %d px: Arabic %s%%, dots counted correctly %s%% (missed grids %d) | "
              "English %s%% (missed %d)" % tuple(table[-1]))
        everything.append(np.column_stack([a, np.full(len(a), size)]))
    save_csv("b1_cell_size.csv", ["cell_px", "arabic_accuracy_%", "dot_count_correct_%", "arabic_missed_grids",
                                  "english_accuracy_%", "english_missed_grids"], table)

    D = np.concatenate(everything)
    D = D[D[:, 5] >= 30]                                      # normal working distances
    t, p = D[:, 0], D[:, 1]
    matrix = np.zeros((28, 28), int)
    np.add.at(matrix, (t, p), 1)
    with open(os.path.join(os.path.dirname(__file__), "results", "b1_confusion_matrix.csv"), "w",
              encoding="utf-8-sig") as f:                     # -sig: Excel shows the letters
        f.write("true\\read," + ",".join(ARABIC) + "\n")
        for i in range(28):
            f.write(ARABIC[i] + "," + ",".join(map(str, matrix[i])) + "\n")
    wrong = t != p
    pairs = collections.Counter((ARABIC[a], ARABIC[b]) for a, b in zip(t[wrong], p[wrong]))
    summary = {
        "letters": int(len(t)), "cell_sizes_px": [s for s in SIZES if s >= 30],
        "accuracy_%": pct(~wrong), "top3_accuracy_%": pct(D[:, 4] == 1),
        "accuracy_fonts_in_templates_%": pct(~wrong[D[:, 3] < len(AR_FONTS)]),
        "accuracy_fonts_not_in_templates_%": pct(~wrong[D[:, 3] >= len(AR_FONTS)]),
        "accuracy_by_font_%": {f: pct(~wrong[D[:, 3] == i]) for i, f in enumerate(AR_FONTS + AR_HELD_OUT)},
        "errors": int(wrong.sum()),
        "errors_same_body_wrong_dots": int((wrong & (FAMILY_OF[t] == FAMILY_OF[p])).sum()),
        "most_confused_pairs(true,read,count)": [[a, b, k] for (a, b), k in pairs.most_common(12)]}
    for k, v in summary.items():
        sys.stdout.buffer.write(f"{k}: {v}\n".encode("utf-8"))
    save_json("b1_reader.json", summary)


if __name__ == "__main__":
    main()
