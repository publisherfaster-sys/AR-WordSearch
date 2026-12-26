"""Shared helpers for the measurement scripts."""
import csv
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ar_wordsearch.config import Config  # noqa: E402
from ar_wordsearch.grid import detect_grid, grid_homography, warp_grid  # noqa: E402
from ar_wordsearch.letters import LETTERS, LetterReader  # noqa: E402

RESULTS = os.path.join(ROOT, "experiments", "results")
WORDS = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "EDGE", "BLUR", "MATCH"]
# fonts that are NOT in the template set: an honest test of the reader
HELD_OUT_FONTS = ["trebucbd.ttf", "segoeuib.ttf", "georgiab.ttf", "consolab.ttf", "ARIALNB.TTF"]
TEMPLATE_FONTS = ["arialbd.ttf", "arial.ttf", "verdanab.ttf", "calibrib.ttf", "timesbd.ttf",
                  "tahomabd.ttf", "courbd.ttf"]


def save_csv(name, header, rows):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"-> {os.path.relpath(path, ROOT)}")


def save_json(name, data):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"-> {os.path.relpath(path, ROOT)}")


def to_small(gray, cfg):
    s = min(1.0, cfg.detect_width / float(gray.shape[1]))
    if s == 1.0:
        return gray
    return cv2.resize(gray, (cfg.detect_width, int(round(gray.shape[0] * s))),
                      interpolation=cv2.INTER_AREA)


def read_frame(gray, truth, cfg, reader):
    """Detect + read one frame and compare with the true grid (list of strings).

    The best of the 4 rotations is used (the truth tells which one is right).
    Returns None if no grid is detected, else a dict with:
      correct, total, scores (n,26) and truth indices (n,) of the read cells.
    """
    det = detect_grid(gray, to_small(gray, cfg), cfg)
    if det is None:
        return None
    H, _ = grid_homography(det.corners, det.rows, det.cols, cfg.cell)
    warp = warp_grid(gray, H, det.rows, det.cols, cfg.cell)
    glyphs, present, holes = reader.extract(warp, det.rows, det.cols, cfg.cell)
    want = np.array([[reader.alphabet.index(ch) for ch in row] for row in truth])
    best = None
    for k in range(4):
        g, seen, feat = reader.rotate(glyphs, present, holes, k)
        if g.shape[:2] != want.shape:
            continue
        scores = reader.score(g, feat)
        correct = int(((scores.argmax(-1) == want) & seen).sum())
        if best is None or correct > best["correct"]:
            best = {"correct": correct, "total": want.size, "scores": scores[seen],
                    "truth": want[seen], "glyphs": g[seen], "holes": feat[seen],
                    "det": det}
    if best is None:                       # wrong grid size: every letter counts as wrong
        return {"correct": 0, "total": want.size, "scores": np.zeros((0, len(reader.alphabet)), np.float32),
                "truth": np.zeros(0, int), "glyphs": None, "holes": None, "det": det}
    return best
