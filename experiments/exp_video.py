"""T4/T5 experiment: the complete application on a video with ground truth.

    python tools/make_demo_video.py            (creates data/synthetic_demo.mp4)
    python experiments/exp_video.py

Measures: median FPS, time per stage, share of frames with a full detection,
frames per state, the projection error (drawn grid corners vs true corners)
and whether the right words are found for each sheet in the video.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import Config, save_json  # noqa: E402
from ar_wordsearch.grid import align_corners  # noqa: E402
from ar_wordsearch.pipeline import TRACK, Pipeline  # noqa: E402
from ar_wordsearch.search import find_exact  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="data/synthetic_demo.mp4")
    args = p.parse_args()
    with open(os.path.splitext(args.video)[0] + "_truth.json", encoding="utf-8") as f:
        truth = json.load(f)
    words = truth["words"]
    pipe = Pipeline(words, Config())
    cap = cv2.VideoCapture(args.video)

    errors, hand_errors, timeline = [], [], []
    tracked = visible = hand_frames = hand_tracked = 0
    word_checks = wrong_words = letter_frames = letter_errors = 0
    for info in truth["frames"]:
        ok, frame = cap.read()
        if not ok:
            break
        pipe.process(frame)
        timeline.append(pipe.state)
        if info["corners"] is None:
            continue
        visible += 1
        hand_frames += info["hand"]
        if pipe.state != TRACK:
            continue
        tracked += 1
        hand_tracked += info["hand"]
        drawn = pipe.smoother.value                        # the pose used for drawing
        err = align_corners(drawn, np.float32(info["corners"]))[2]
        (hand_errors if info["hand"] else errors).append(err)
        # are the letters and the words right for the sheet that is visible now?
        grid = info["grid"]
        if pipe.reading is not None and pipe.reading.letters.shape == (len(grid), len(grid[0])):
            letter_frames += 1
            letter_errors += int(sum(a != b for row, want in zip(pipe.reading.rows_as_text(), grid)
                                     for a, b in zip(row, want)))
        for res in pipe.results:
            word_checks += 1
            really_there = bool(find_exact([list(r) for r in grid], res.word))
            wrong_words += res.found != really_there

    stats = pipe.stats()
    out = {
        "video": args.video, "frames": stats["frames"],
        "median_fps": stats["median_fps"],
        "stage_ms_mean": stats["stage_ms_mean"],
        "full_detection_ratio": stats["full_detection_ratio"],
        "state_frames": stats["state_frames"],
        "searches": stats["searches"],
        "frames_with_sheet": visible,
        "frames_tracked_with_overlay": tracked,
        "frames_with_hand": hand_frames, "frames_with_hand_still_tracked": hand_tracked,
        "drawn_corner_error_px": {"mean": round(float(np.mean(errors)), 2),
                                  "p95": round(float(np.percentile(errors, 95)), 2),
                                  "max": round(float(np.max(errors)), 2)},
        "drawn_corner_error_with_hand_px": {"mean": round(float(np.mean(hand_errors)), 2),
                                            "max": round(float(np.max(hand_errors)), 2)} if hand_errors else None,
        "tracker_vs_detection_error_px": stats["corner_reprojection_error_px"],
        "wrong_letters_per_tracked_frame": round(letter_errors / max(1, letter_frames), 3),
        "word_decisions_checked": word_checks, "wrong_word_decisions": wrong_words,
    }
    print(json.dumps(out, indent=2))
    save_json("t5_video.json", out)
    # compact state timeline, e.g. SEARCH x20, LOCK x3, ...
    runs, last = [], None
    for s in timeline:
        if s == last:
            runs[-1][1] += 1
        else:
            runs.append([s, 1])
            last = s
    print("timeline:", ", ".join(f"{s} x{n}" for s, n in runs))


if __name__ == "__main__":
    main()
