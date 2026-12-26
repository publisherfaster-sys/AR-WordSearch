"""T6: compare the NumPy modules with OpenCV on the project's own images.

    python -m t6_from_scratch.compare

Every line has a fixed tolerance; the script exits with an error if one is
exceeded. Results: experiments/results/t6_comparison.json
"""
import json
import os
import sys
import time

import cv2
import numpy as np

from ar_wordsearch.config import Config
from ar_wordsearch.grid import detect_grid, grid_homography
from ar_wordsearch.letters import LETTERS, LetterReader
from ar_wordsearch.preprocess import binarize

from .homography import apply_homography, dlt_homography, ransac_homography
from .matching import match_ncc
from .morphology import closing, component_stats, connected_components, dilate, erode, opening
from .warping import warp_perspective

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES = ["data/examples/example_1.png", "data/examples/example_2.jpg"]


def timed(fn, *args, **kw):
    t = time.perf_counter()
    out = fn(*args, **kw)
    return out, 1000 * (time.perf_counter() - t)


def same_partition(a, b):
    """True if two label images describe the same regions (numbers may differ)."""
    pairs = np.unique(np.stack([a.ravel(), b.ravel()]), axis=1)
    return len(np.unique(pairs[0])) == pairs.shape[1] == len(np.unique(pairs[1]))


def load(path):
    img = cv2.imread(os.path.join(ROOT, path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        sys.exit(f"cannot read {path}")
    s = min(1.0, 1280.0 / img.shape[1])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def compare_image(gray, reader, cfg):
    rows = []

    def add(name, value, limit, mine_ms, cv_ms, unit):
        rows.append({"check": name, "difference": round(float(value), 6), "limit": limit, "unit": unit,
                     "ok": bool(value <= limit), "numpy_ms": round(mine_ms, 1), "opencv_ms": round(cv_ms, 2)})

    s = min(1.0, cfg.detect_width / gray.shape[1])
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    det = detect_grid(gray, small, cfg)
    if det is None:
        sys.exit("no grid found in the image")
    size = (det.cols * cfg.cell, det.rows * cfg.cell)
    H_ref, H_inv = grid_homography(det.corners, det.rows, det.cols, cfg.cell)

    # --- homography: 4 corners, then many noisy pairs with 30% outliers
    dst = np.float32([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]])
    H, ms = timed(dlt_homography, det.corners, dst)
    Hc, cms = timed(cv2.getPerspectiveTransform, det.corners, dst)
    gx, gy = np.meshgrid(np.linspace(0, size[0], 12), np.linspace(0, size[1], 12))
    grid_pts = np.column_stack([gx.ravel(), gy.ravel()])
    img_pts = apply_homography(H_inv, grid_pts)

    def gap(A, B):
        return np.linalg.norm(apply_homography(A, img_pts) - apply_homography(B, img_pts), axis=1).max()

    add("DLT, 4 corners vs getPerspectiveTransform", gap(H, Hc), 0.01, ms, cms, "px")
    rng = np.random.default_rng(1)
    noisy = grid_pts + rng.normal(0, 0.5, grid_pts.shape)
    H, ms = timed(dlt_homography, img_pts, noisy)
    (Hc, _), cms = timed(cv2.findHomography, img_pts, noisy, 0)
    add("DLT, 144 noisy points vs findHomography", gap(H, Hc), 0.5, ms, cms, "px")
    bad = rng.random(len(noisy)) < 0.3
    noisy[bad] += rng.uniform(30, 150, (int(bad.sum()), 2))
    (H, mask), ms = timed(ransac_homography, img_pts, noisy, 3.0)
    (Hc, _), cms = timed(cv2.findHomography, img_pts, noisy, cv2.RANSAC, 3.0)
    add("RANSAC, 30% outliers vs findHomography", gap(H, Hc), 0.5, ms, cms, "px")
    add("RANSAC, outliers accepted as inliers", int((mask & bad).sum()), 0, ms, cms, "points")

    # --- inverse warping
    mine, ms = timed(warp_perspective, gray, H_ref, size)
    ref, cms = timed(cv2.warpPerspective, gray, H_ref, size, flags=cv2.INTER_LINEAR)
    d = np.abs(mine.astype(int) - ref.astype(int))
    add("warp, mean gray level difference", d.mean(), 0.5, ms, cms, "levels")
    add("warp, 99.9th percentile of the difference", np.percentile(d, 99.9), 4, ms, cms, "levels")
    warped = ref

    # --- NCC: a real glyph of this grid searched in the whole warped grid
    template = warped[cfg.cell:2 * cfg.cell, cfg.cell:2 * cfg.cell]
    mine, ms = timed(match_ncc, warped, template)
    ref, cms = timed(cv2.matchTemplate, warped, template, cv2.TM_CCOEFF_NORMED)
    add("NCC map, max difference", np.abs(mine - ref).max(), 0.001, ms, cms, "score")
    # ... and the reader's decision with our NCC instead of the matrix product
    glyphs, present, _ = reader.extract(warped, det.rows, det.cols, cfg.cell)
    want = reader.score(glyphs).argmax(-1)
    wrong = 0
    for r, c in np.argwhere(present)[:12]:
        sc = [match_ncc(glyphs[r, c], t)[0, 0] for t in reader.glyphs.reshape(-1, *reader.glyphs.shape[2:])]
        wrong += np.max(np.reshape(sc, (-1, len(LETTERS))), axis=0).argmax() != want[r, c]
    add("letters read differently with our NCC (12 cells)", wrong, 0, 0, 0, "letters")

    # --- morphology on the gray grid and on its binary version
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary = binarize(warped)
    for name, fn, op in (("erosion", erode, cv2.MORPH_ERODE), ("dilation", dilate, cv2.MORPH_DILATE),
                         ("opening", opening, cv2.MORPH_OPEN), ("closing", closing, cv2.MORPH_CLOSE)):
        worst = ms = cms = 0
        for img in (warped, binary):
            mine, a = timed(fn, img, kernel)
            ref, b = timed(cv2.morphologyEx, img, op, kernel)
            worst, ms, cms = max(worst, int((mine != ref).sum())), ms + a, cms + b
        add(f"{name}, different pixels", worst, 0, ms, cms, "pixels")

    for conn in (4, 8):
        (n, labels), ms = timed(connected_components, binary, conn)
        (nc, lc, stats, _), cms = timed(cv2.connectedComponentsWithStats, binary, connectivity=conn)
        bad_cc = abs(n - nc) + (0 if same_partition(labels, lc) else 1)
        bad_cc += int(not np.array_equal(np.sort(component_stats(n, labels)[1:], axis=0), np.sort(stats[1:], axis=0)))
        add(f"components ({conn}-connected, {nc - 1} regions)", bad_cc, 0, ms, cms, "mismatches")
    return rows


def main():
    cfg = Config()
    reader = LetterReader(cfg=cfg)
    report = {path: compare_image(load(path), reader, cfg) for path in IMAGES}
    failed = 0
    for path, rows in report.items():
        print(f"\n{path}")
        for r in rows:
            failed += not r["ok"]
            print(f"  {'ok  ' if r['ok'] else 'FAIL'} {r['check']:<50} {r['difference']:<10g}"
                  f"(limit {r['limit']} {r['unit']})   {r['numpy_ms']} ms / OpenCV {r['opencv_ms']} ms")
    out = os.path.join(ROOT, "experiments", "results", "t6_comparison.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n-> {os.path.relpath(out, ROOT)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
