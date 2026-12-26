"""Render a SYNTHETIC test video (no camera needed) with ground truth.

    python tools/make_demo_video.py --out data/synthetic_demo.mp4

The video simulates a camera looking at a printed sheet that moves, rotates
and tilts, is partly covered by a hand, gets motion-blurred, is removed and
is finally replaced by a different sheet. The true grid corners of every
frame are written next to the video (<name>_truth.json) so the projection
error can be measured. It is a development tool: it does not replace the real
camera test required by the project.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ar_wordsearch.search import load_words  # noqa: E402
from tools import synth  # noqa: E402


def smooth(t):
    """0..1 -> 0..1 with zero speed at both ends."""
    t = float(np.clip(t, 0, 1))
    return t * t * (3 - 2 * t)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--words", default="words.txt")
    p.add_argument("--out", default="data/synthetic_demo.mp4")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--noise", type=float, default=3.0)
    args = p.parse_args()

    words = load_words(args.words)
    size = (1280, 720)
    bg = synth.make_background(size, seed=3)
    fits = lambda n: [w for w in words if len(w) <= n]
    grid_a, _ = synth.make_puzzle(12, 12, fits(12)[:-1], seed=5)       # last word is absent
    sheet_a, corners_a = synth.render_sheet(grid_a, words, font="arialbd.ttf")
    grid_b, _ = synth.make_puzzle(9, 14, fits(9)[:5], seed=9)
    sheet_b, corners_b = synth.render_sheet(grid_b, words, font="verdanab.ttf")

    frames, truth = [], []

    def add(sheet, corners, grid, hand=None, blur=0, blur_angle=0.0, light=0.25, **pose):
        i = len(frames)
        if sheet is None:
            frame = synth.render_scene(np.full((10, 10, 3), 255, np.uint8), np.eye(3) * 1e-6 + np.diag([0, 0, 1]),
                                       size, bg, light=light, light_angle=40, noise=args.noise, seed=i)
            truth.append({"frame": i, "corners": None, "grid": None, "hand": False})
        else:
            H = synth.pose_homography(corners, 60, out_size=size, **pose)
            frame = synth.render_scene(sheet, H, size, bg, light=light, light_angle=40 + i * 0.3,
                                       noise=args.noise, blur=blur, blur_angle=blur_angle,
                                       hand=hand, seed=i)
            truth.append({"frame": i, "corners": synth.project_points(corners, H).tolist(),
                          "grid": grid, "hand": hand is not None, "blur": blur})
        frames.append(frame)

    # 1. empty desk
    for i in range(20):
        add(None, None, None)
    # 2. sheet A: slow drift, rotation and tilt
    for i in range(130):
        t = i / 129.0
        add(sheet_a, corners_a, grid_a, cell_px=36 + 6 * np.sin(2 * np.pi * t),
            yaw=22 * np.sin(2 * np.pi * t), pitch=-18 * np.sin(np.pi * t),
            roll=8 + 25 * smooth(t), shift=(60 * np.sin(2 * np.pi * t), 15 * np.cos(2 * np.pi * t)))
    last = dict(cell_px=36.0, yaw=0.0, pitch=0.0, roll=33.0, shift=(0.0, 15.0))
    # 3. a hand slides over the sheet and leaves again
    for i in range(80):
        t = i / 79.0
        reach = np.sin(np.pi * t)
        tip = (980 - 330 * reach, 640 - 330 * reach)
        add(sheet_a, corners_a, grid_a, hand=dict(tip=tip, size=150, angle=45), **last)
    # 4. quick rotation by 90 degrees while zooming out a little
    for i in range(50):
        t = smooth(i / 49.0)
        add(sheet_a, corners_a, grid_a, cell_px=36 - 6 * t, yaw=10 * np.sin(np.pi * t), pitch=0.0,
            roll=33 + 90 * t, shift=(0.0, 15.0))
    # 5. fast shake: motion blur
    for i in range(16):
        dx = 70 * np.sin(i * 1.3)
        add(sheet_a, corners_a, grid_a, blur=17, blur_angle=10, cell_px=30.0, yaw=0.0, pitch=0.0,
            roll=123.0, shift=(dx, 15.0))
    for i in range(40):
        add(sheet_a, corners_a, grid_a, cell_px=30.0, yaw=0.0, pitch=0.0, roll=123.0, shift=(0.0, 15.0))
    # 6. the sheet is taken away
    for i in range(30):
        add(None, None, None)
    # 7. a different sheet (9x14, other font), upside down and tilted
    for i in range(110):
        t = i / 109.0
        add(sheet_b, corners_b, grid_b, cell_px=38.0, yaw=-20 + 30 * smooth(t), pitch=12.0,
            roll=180 + 12 * np.sin(2 * np.pi * t), shift=(20 * np.sin(2 * np.pi * t), 0.0), light=0.4)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, size)
    for frame in frames:
        writer.write(frame)
    writer.release()
    base = os.path.splitext(args.out)[0]
    with open(base + "_truth.json", "w", encoding="utf-8") as f:
        json.dump({"words": words, "frames": truth}, f)
    print(f"saved {args.out} ({len(frames)} frames) and {base}_truth.json")


if __name__ == "__main__":
    main()
