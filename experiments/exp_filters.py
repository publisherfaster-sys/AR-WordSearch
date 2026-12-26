"""T1 experiments (synthetic frames):

  1. Gaussian vs Median vs Bilateral filter: PSNR, time, effect on letter reading
  2. Otsu vs Adaptive threshold (and background normalisation / CLAHE) under
     uneven lighting
  3. synthetic motion blur: effect on detection and reading

    python experiments/exp_filters.py
"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import WORDS, Config, LetterReader, read_frame, save_csv  # noqa: E402
from ar_wordsearch import preprocess as P  # noqa: E402
from tools import synth  # noqa: E402

N_SCENES = 10


def scenes(light=0.0, cell_px=30):
    out = []
    for i in range(N_SCENES):
        rng = np.random.default_rng(i)
        grid, _ = synth.make_puzzle(12, 12, WORDS, seed=i)
        sheet, corners = synth.render_sheet(grid, WORDS)
        H = synth.pose_homography(corners, 60, cell_px=cell_px, yaw=float(rng.uniform(-20, 20)),
                                  pitch=float(rng.uniform(-20, 20)), roll=float(rng.uniform(-180, 180)))
        frame = synth.render_scene(sheet, H, light=light, light_angle=i * 36.0, seed=i)
        out.append((cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), grid))
    return out


def accuracy(frames, cfg, reader):
    """(detection rate, letter accuracy over all letters of all frames)."""
    found = correct = total = 0
    for gray, grid in frames:
        res = read_frame(gray, grid, cfg, reader)
        total += len(grid) * len(grid[0])
        if res is not None:
            found += 1
            correct += res["correct"]
    return found / len(frames), correct / total


def main():
    cfg = Config()
    reader = LetterReader(cfg=cfg)
    clean = scenes()

    # 1. noise filters --------------------------------------------------
    rows = []
    noises = {"gaussian sigma=15": lambda g, i: P.add_gaussian_noise(g, 15, np.random.default_rng(i)),
              "gaussian sigma=30": lambda g, i: P.add_gaussian_noise(g, 30, np.random.default_rng(i)),
              "salt&pepper 5%": lambda g, i: P.add_salt_pepper(g, 0.05, np.random.default_rng(i))}
    for noise_name, add in noises.items():
        noisy = [(add(g, i), grid) for i, (g, grid) in enumerate(clean)]
        for method in ("none", "gaussian", "median", "bilateral"):
            t0 = time.perf_counter()
            filtered = [(P.denoise(g, method), grid) for g, grid in noisy]
            ms = (time.perf_counter() - t0) * 1000 / len(noisy)
            psnr = float(np.mean([P.psnr(c[0], f[0]) for c, f in zip(clean, filtered)]))
            det, acc = accuracy(filtered, cfg, reader)
            rows.append([noise_name, method, round(psnr, 2), round(ms, 2), round(det, 2), round(100 * acc, 2)])
            print(f"{noise_name:18s} {method:9s} PSNR {psnr:5.2f} dB  {ms:5.2f} ms  "
                  f"detected {det:.0%}  letters {acc:.2%}")
    save_csv("t1_filters.csv", ["noise", "filter", "psnr_db", "ms_per_frame", "detection_rate",
                                "letter_accuracy_%"], rows)

    # 2. thresholding under uneven lighting -------------------------------
    rows = []
    for light in (0.0, 0.5, 0.8):
        frames = scenes(light=light)
        for method in ("otsu", "adaptive", "clahe", "bgnorm"):
            det, acc = accuracy(frames, Config(binarize=method), LetterReader(cfg=Config(binarize=method)))
            rows.append([light, method, round(det, 2), round(100 * acc, 2)])
            print(f"lighting {light:.1f}  {method:8s} detected {det:.0%}  letters {acc:.2%}")
    save_csv("t1_threshold.csv", ["lighting_strength", "threshold", "detection_rate",
                                  "letter_accuracy_%"], rows)

    # 3. motion blur -----------------------------------------------------
    rows = []
    for length in (1, 5, 9, 13, 17, 25):
        blurred = [(P.motion_blur(g, length, 30.0), grid) for g, grid in clean]
        sharp = float(np.mean([P.sharpness(g) for g, _ in blurred]))
        det, acc = accuracy(blurred, cfg, reader)
        rows.append([length, round(sharp, 1), round(det, 2), round(100 * acc, 2)])
        print(f"motion blur {length:2d} px  sharpness {sharp:7.1f}  detected {det:.0%}  letters {acc:.2%}")
    save_csv("t1_motion_blur.csv", ["blur_length_px", "laplacian_variance", "detection_rate",
                                    "letter_accuracy_%"], rows)


if __name__ == "__main__":
    main()
