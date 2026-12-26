"""B2 - free-path words."""
import numpy as np

from ar_wordsearch.config import Config
from ar_wordsearch.freepath import build_trie, find_paths, solve_free
from ar_wordsearch.grid import CellMap
from ar_wordsearch.overlay import build_canvas
from ar_wordsearch.pipeline import TRACK, Pipeline
from ar_wordsearch.search import Match, WordResult
from tests.test_search import reading_of
from tools import synth


# the example of the project description: CAMERA bends
GRID = ["PCAFQ", "ALSMC", "HWBEX", "BARPW", "EXCDZ"]
CAMERA = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 2), (3, 1)]


def test_trie_shares_prefixes():
    trie = build_trie(["CAT", "CAR"])
    assert list(trie) == ["C"] and set(trie["C"]["A"]) == {"T", "R"}


def test_finds_the_bent_word():
    paths = find_paths(GRID, build_trie(["CAMERA", "PIXEL"]))
    assert paths["CAMERA"] == [CAMERA]
    assert not paths.get("PIXEL")


def test_a_cell_is_never_used_twice():
    assert not find_paths(["ABX", "XXX"], build_trie(["ABA"])).get("ABA")
    assert len(find_paths(["ABA", "XXX"], build_trie(["ABA"]))["ABA"]) == 2      # both directions


def test_all_paths_and_words_that_contain_words():
    paths = find_paths(["TXT", "XAX", "XCX"], build_trie(["CAT", "CA"]))
    assert sorted(p[-1] for p in paths["CAT"]) == [(0, 0), (0, 2)]
    assert paths["CA"] == [[(2, 1), (1, 1)]]


def test_solve_free_reports_absent_words():
    res = {r.word: r for r in solve_free(reading_of(GRID), ["CAMERA", "TENSOR"])}
    assert res["CAMERA"].found and res["CAMERA"].matches[0].cells == CAMERA
    assert not res["TENSOR"].found


def test_bent_words_on_camera_frames():
    words = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "EDGE"]
    grid, placed = synth.make_puzzle(10, 10, words, seed=4, bent=True)
    sheet, corners = synth.render_sheet(grid, words)
    H = synth.pose_homography(corners, 60, cell_px=42, yaw=10, roll=100)
    pipe = Pipeline(words, free=True)
    for i in range(20):
        pipe.process(synth.render_scene(sheet, H, noise=3, seed=i))
    assert pipe.state == TRACK and pipe.reading.rows_as_text() == grid
    for r in pipe.results:
        assert placed[r.word] in [m.cells for m in r.matches]


# ---- drawing and key `n`: independent of the search ------------------------
def two_paths():
    return [WordResult("CAT", found=True, free=True, matches=[
        Match((0, 0), None, [(0, 0), (1, 1), (0, 2)]), Match((4, 0), None, [(4, 0), (3, 1), (4, 2)])])]


def test_only_the_shown_path_is_drawn_and_it_bends():
    cfg, cells = Config(), CellMap(5, 5, 40)
    alpha = build_canvas(cells, two_paths(), cfg)[:, :, 3]
    assert alpha[60, 60] > 0 and alpha[20, 60] == 0          # through (1,1), not straight
    assert alpha[100:].max() == 0                             # the second path is not drawn


def test_key_n_shows_the_next_path_and_wraps():
    pipe = Pipeline(["CAT"], free=True)
    pipe.cell_map = CellMap(5, 5, 40)
    pipe._set_results(two_paths())
    first = pipe.canvas
    pipe.next_path()
    assert pipe.results[0].shown == 1 and pipe.canvas[180, 20, 3] > 0
    pipe.next_path()
    assert pipe.results[0].shown == 0 and np.array_equal(pipe.canvas, first)
