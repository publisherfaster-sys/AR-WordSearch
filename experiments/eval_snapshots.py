"""Reading accuracy on REAL snapshots taken with the camera (key: s).

    python experiments/eval_snapshots.py --images snapshots --answer data/sample_sheet_answer.json

Every *_raw.png (or any image) in the folder is processed as a single frame:
grid detection, perspective warp, letter reading. The letters are compared
with the answer key written by tools/make_sheet.py. Results go to
experiments/results/snapshots.csv - these are the numbers for the report.
"""
import argparse
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import Config, LetterReader, read_frame, save_csv  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", default="snapshots")
    p.add_argument("--answer", default="data/sample_sheet_answer.json")
    args = p.parse_args()
    with open(args.answer, encoding="utf-8") as f:
        grid = json.load(f)["grid"]
    cfg = Config()
    reader = LetterReader(cfg=cfg)
    names = sorted(f for f in os.listdir(args.images)
                   if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")) and "_ar." not in f)
    if not names:
        sys.exit(f"no images in {args.images}")
    rows, correct, total = [], 0, 0
    for name in names:
        img = cv2.imread(os.path.join(args.images, name))
        if img is None:
            continue
        if img.shape[1] > cfg.frame_width:
            s = cfg.frame_width / img.shape[1]
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        res = read_frame(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), grid, cfg, reader)
        n = len(grid) * len(grid[0])
        total += n
        if res is None:
            rows.append([name, "no grid", "", 0, n, 0.0])
            print(f"{name}: no grid detected")
            continue
        correct += res["correct"]
        det = res["det"]
        rows.append([name, "ok", f"{det.rows}x{det.cols}", res["correct"], n,
                     round(100.0 * res["correct"] / n, 2)])
        print(f"{name}: grid {det.rows}x{det.cols}  letters {res['correct']}/{n}")
    print(f"TOTAL: {correct}/{total} letters correct ({100.0 * correct / max(1, total):.2f}%)")
    save_csv("snapshots.csv", ["image", "detection", "grid", "correct_letters", "letters", "accuracy_%"], rows)


if __name__ == "__main__":
    main()
