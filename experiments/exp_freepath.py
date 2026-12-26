"""B2: time of the free-path search on a 16x16 grid with ten words.

    python experiments/exp_freepath.py

It must stay within one frame: 66.7 ms at the required 15 FPS.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import save_json  # noqa: E402
from ar_wordsearch.freepath import build_trie, find_paths  # noqa: E402
from tools import synth  # noqa: E402

WORDS = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "EDGE", "BLUR", "MATCH", "TENSOR", "VISION"]


def main():
    times, missing, paths_per_word = [], 0, []
    for seed in range(50):
        grid, placed = synth.make_puzzle(16, 16, WORDS, seed=seed, bent=True)
        t = time.perf_counter()
        found = find_paths([list(row) for row in grid], build_trie(WORDS))
        times.append(1000 * (time.perf_counter() - t))
        missing += sum(cells not in found.get(w, []) for w, cells in placed.items())
        paths_per_word += [len(found.get(w, [])) for w in WORDS]
    result = {"grids": len(times), "words": len(WORDS), "hidden_paths_not_found": missing,
              "median_ms": round(float(np.median(times)), 2), "max_ms": round(max(times), 2),
              "frame_budget_ms": 66.7, "mean_paths_per_word": round(float(np.mean(paths_per_word)), 2)}
    print(result)
    save_json("b2_search_time.json", result)


if __name__ == "__main__":
    main()
