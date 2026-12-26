"""T3 experiment (synthetic frames): Confusion Matrix of the letter reader.

  * letters are read from complete synthetic camera frames (perspective,
    lighting, noise), with fonts that are in the template set and fonts that
    are NOT, at several distances
  * output: confusion matrix, most confused pairs, accuracy per cell size,
    top-3 accuracy, and the effect of the second feature (holes)

    python experiments/exp_reader.py
"""
import collections
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import (HELD_OUT_FONTS, LETTERS, TEMPLATE_FONTS, WORDS, Config,  # noqa: E402
                                LetterReader, read_frame, save_csv, save_json)
from ar_wordsearch.letters import EXPECTED_HOLES  # noqa: E402
from tools import synth  # noqa: E402

N_SCENES = 100


def main():
    cfg = Config()
    reader = LetterReader(cfg=cfg, use_holes=False)       # plain template matching
    rng = np.random.default_rng(11)
    fonts = HELD_OUT_FONTS + TEMPLATE_FONTS
    scores, truth, cell_px, held, holes = [], [], [], [], []
    missed = done = attempt = 0
    while done < N_SCENES:
        attempt += 1
        font = fonts[attempt % len(fonts)]
        rows, cols = int(rng.integers(8, 17)), int(rng.integers(8, 17))
        size = float(rng.uniform(22, 46))
        pose = dict(cell_px=size, yaw=float(rng.uniform(-30, 30)), pitch=float(rng.uniform(-30, 30)),
                    roll=float(rng.uniform(-180, 180)))
        grid, _ = synth.make_puzzle(rows, cols, WORDS, seed=500 + attempt)
        sheet, corners = synth.render_sheet(grid, WORDS, font=font)
        H = synth.pose_homography(corners, 60, **pose)
        c = synth.project_points(corners, H)
        if c[:, 0].min() < 12 or c[:, 1].min() < 12 or c[:, 0].max() > 1268 or c[:, 1].max() > 708:
            continue                                       # sheet not fully visible
        done += 1
        frame = synth.render_scene(sheet, H, light=float(rng.uniform(0, 0.5)),
                                   light_angle=float(rng.uniform(0, 360)),
                                   noise=float(rng.uniform(0, 6)), seed=attempt)
        res = read_frame(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), grid, cfg, reader)
        if res is None or res["glyphs"] is None:
            missed += 1
            continue
        n = len(res["truth"])
        scores.append(res["scores"])
        truth.append(res["truth"])
        holes.append(res["holes"])
        cell_px += [size] * n
        held += [font in HELD_OUT_FONTS] * n

    S, t, h = np.concatenate(scores), np.concatenate(truth), np.concatenate(holes)
    cell_px, held = np.array(cell_px), np.array(held)
    pred = S.argmax(1)
    ok = pred == t
    top3 = (np.argsort(-S, axis=1)[:, :3] == t[:, None]).any(1)

    matrix = np.zeros((26, 26), int)
    for a, b in zip(t, pred):
        matrix[a, b] += 1
    save_csv("t3_confusion_matrix.csv", ["true\\read"] + list(LETTERS),
             [[LETTERS[i]] + matrix[i].tolist() for i in range(26)])

    pairs = collections.Counter((LETTERS[a], LETTERS[b]) for a, b in zip(t, pred) if a != b)
    by_size = {f"{lo}-{hi}px": round(100 * float(ok[(cell_px >= lo) & (cell_px < hi)].mean()), 2)
               for lo, hi in ((22, 26), (26, 32), (32, 40), (40, 47))}

    # second feature: number of holes
    def with_holes(weight, two_sided):
        diff = h[:, None].astype(np.float32) - EXPECTED_HOLES[None, :]
        penalty = np.minimum(np.abs(diff), 2) if two_sided else np.clip(diff, 0, 2)
        return round(100 * float(((S - weight * penalty).argmax(1) == t).mean()), 2)

    summary = {
        "scenes": N_SCENES, "scenes_without_detection": missed, "letters": int(len(t)),
        "accuracy_%": round(100 * float(ok.mean()), 2),
        "top3_accuracy_%": round(100 * float(top3.mean()), 2),
        "accuracy_fonts_in_templates_%": round(100 * float(ok[~held].mean()), 2),
        "accuracy_fonts_not_in_templates_%": round(100 * float(ok[held].mean()), 2),
        "accuracy_by_cell_size_%": by_size,
        "most_confused_pairs(true,read,count)": [[a, b, n] for (a, b), n in pairs.most_common(12)],
        "mean_confidence_correct": round(float(S.max(1)[ok].mean()), 3),
        "mean_confidence_wrong": round(float(S.max(1)[~ok].mean()), 3) if (~ok).any() else None,
        "second_feature_holes": {
            "template_matching_only_%": round(100 * float(ok.mean()), 2),
            "holes_one_sided_w0.03_%": with_holes(0.03, False),
            "holes_one_sided_w0.06_%": with_holes(0.06, False),
            "holes_two_sided_w0.03_%": with_holes(0.03, True),
            "holes_two_sided_w0.06_%": with_holes(0.06, True),
            "hole_count_correct_%": round(100 * float((h == EXPECTED_HOLES[t]).mean()), 2)},
    }
    for k, v in summary.items():
        print(f"{k}: {v}")
    save_json("t3_reader.json", summary)


if __name__ == "__main__":
    main()
