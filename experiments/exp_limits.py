"""T4 experiment (synthetic frames): limits of the system.

  1. smallest cell size (pixels in the 1280x720 frame) that is still read correctly
  2. largest tilt angle of the sheet that is tolerated

    python experiments/exp_limits.py
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import WORDS, Config, LetterReader, read_frame, save_csv  # noqa: E402
from tools import synth  # noqa: E402

N = 12


def run(make_pose, cfg, reader, rows=12, cols=12):
    found = correct = total = perfect = 0
    for i in range(N):
        grid, _ = synth.make_puzzle(rows, cols, WORDS, seed=i)
        sheet, corners = synth.render_sheet(grid, WORDS, font=["arialbd.ttf", "verdanab.ttf", "timesbd.ttf"][i % 3])
        H = synth.pose_homography(corners, 60, **make_pose(i))
        frame = synth.render_scene(sheet, H, light=0.3, light_angle=i * 30.0, noise=3, seed=i)
        res = read_frame(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), grid, cfg, reader)
        total += rows * cols
        if res is not None:
            found += 1
            correct += res["correct"]
            perfect += res["correct"] == res["total"]
    return found / N, correct / total, perfect / N


def main():
    cfg = Config()
    reader = LetterReader(cfg=cfg)

    rows = []
    for size in (14, 16, 18, 20, 22, 24, 26, 28, 32, 36, 40):
        det, acc, perfect = run(lambda i: dict(cell_px=size, yaw=10 * np.sin(i), pitch=10 * np.cos(i),
                                               roll=i * 30.0), cfg, reader)
        rows.append([size, round(det, 2), round(100 * acc, 2), round(perfect, 2)])
        print(f"cell {size:2d} px   detected {det:.0%}   letters {acc:.2%}   perfect grids {perfect:.0%}")
    save_csv("t4_cell_size.csv", ["cell_px", "detection_rate", "letter_accuracy_%", "perfect_grid_rate"], rows)

    rows = []
    for tilt in (0, 15, 30, 40, 50, 55, 60, 65, 70):
        # tilt around a random in-plane axis, sheet kept at a comfortable distance
        det, acc, perfect = run(lambda i: dict(cell_px=44, yaw=tilt * np.cos(i * 0.9), pitch=tilt * np.sin(i * 0.9),
                                               roll=i * 30.0), cfg, reader, rows=10, cols=10)
        rows.append([tilt, round(det, 2), round(100 * acc, 2), round(perfect, 2)])
        print(f"tilt {tilt:2d} deg   detected {det:.0%}   letters {acc:.2%}   perfect grids {perfect:.0%}")
    save_csv("t4_tilt.csv", ["tilt_deg", "detection_rate", "letter_accuracy_%", "perfect_grid_rate"], rows)


if __name__ == "__main__":
    main()
