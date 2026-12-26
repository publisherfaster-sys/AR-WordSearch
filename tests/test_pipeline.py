"""T4/T5 - the complete state machine on synthetic frames."""
import cv2
import numpy as np
import pytest

from ar_wordsearch.config import Config
from ar_wordsearch.grid import CellMap, align_corners, grid_homography
from ar_wordsearch.overlay import build_canvas, project_overlay
from ar_wordsearch.pipeline import LOST, READ, SEARCH, TRACK, Pipeline
from ar_wordsearch.search import solve

pytest.importorskip("PIL")
from tools import synth  # noqa: E402

HIDDEN = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "EDGE", "BLUR"]
WORDS = HIDDEN + ["TENSOR"]                       # TENSOR is not in the grid
BG = synth.make_background()


def make(rows=12, cols=12, font="arialbd.ttf"):
    grid, placed = synth.make_puzzle(rows, cols, HIDDEN, seed=rows + cols)
    sheet, corners = synth.render_sheet(grid, WORDS, font=font)
    return grid, placed, sheet, corners


def frame_of(sheet, corners, i=0, hand=None, **pose):
    H = synth.pose_homography(corners, 60, **pose)
    return synth.render_scene(sheet, H, background=BG, light=0.3, noise=3, hand=hand, seed=i), H


def run_static(pipe, sheet, corners, n, **pose):
    for i in range(n):
        frame, H = frame_of(sheet, corners, i, **pose)
        pipe.process(frame)
    return H


@pytest.mark.parametrize("roll", [12, 100, 190, 280])
def test_solves_the_puzzle_in_any_rotation(roll):
    grid, placed, sheet, corners = make()
    pipe = Pipeline(WORDS)
    H = run_static(pipe, sheet, corners, 40, cell_px=36, yaw=15, pitch=-10, roll=roll)
    assert pipe.state == TRACK
    assert pipe.reading.rows_as_text() == grid               # every letter, upright
    results = {r.word: r for r in pipe.results}
    for word in HIDDEN:
        assert results[word].found and not results[word].doubtful
        assert results[word].matches[0].cells == placed[word]
    assert not results["TENSOR"].found
    # corner 0 is the top-left corner of the puzzle, whatever the rotation
    truth = synth.project_points(corners, H)
    assert np.linalg.norm(pipe.corners - truth, axis=1).max() < 3.0


def test_full_detection_runs_in_few_frames_of_a_static_scene():
    _, _, sheet, corners = make()
    pipe = Pipeline(WORDS)
    run_static(pipe, sheet, corners, 150, cell_px=36, roll=20)
    assert pipe.state == TRACK
    assert pipe.detect_calls / pipe.frame_idx <= 0.20
    assert pipe.searches == 1                                 # no repeated search
    assert np.mean(pipe.reproj_errors) < 2.0


def test_lost_when_the_sheet_disappears_then_new_sheet():
    grid, _, sheet, corners = make()
    pipe = Pipeline(WORDS)
    run_static(pipe, sheet, corners, 40, cell_px=36, roll=20)
    assert pipe.state == TRACK
    states = []
    for i in range(20):
        states.append(pipe.state)
        pipe.process(BG.copy())
    assert LOST in states and pipe.state == SEARCH and pipe.results == []
    grid2, _, sheet2, corners2 = make(9, 13, font="verdanab.ttf")
    run_static(pipe, sheet2, corners2, 40, cell_px=40, roll=-30)
    assert pipe.state == TRACK and pipe.reading.rows_as_text() == grid2


def test_tracking_survives_a_hand_and_hides_covered_cells():
    _, _, sheet, corners = make()
    pipe = Pipeline(WORDS)
    pose = dict(cell_px=36, roll=20)
    H = run_static(pipe, sheet, corners, 40, **pose)
    centre = synth.project_points(corners, H).mean(axis=0)
    for i in range(30):
        frame, _ = frame_of(sheet, corners, 100 + i, hand=dict(tip=(centre[0] + 40, centre[1] + 40),
                                                               size=130, angle=45), **pose)
        pipe.process(frame)
        assert pipe.state == TRACK
    assert 0.05 < pipe.covered_frac < 0.45
    truth = synth.project_points(corners, H)
    assert np.linalg.norm(pipe.corners - truth, axis=1).max() < 4.0
    # the overlay must not be drawn on covered cells
    canvas = build_canvas(pipe.cell_map, pipe.results, pipe.cfg)
    _, H_inv = grid_homography(pipe.corners, pipe.rows, pipe.cols, pipe.cfg.cell)
    base = np.zeros((720, 1280, 3), np.uint8)
    with_mask = project_overlay(base.copy(), canvas, H_inv, pipe.covered, 1.0)
    without = project_overlay(base.copy(), canvas, H_inv, None, 1.0)
    assert with_mask.sum() < without.sum()
    run_static(pipe, sheet, corners, 15, **pose)              # the hand leaves
    assert pipe.state == TRACK and pipe.covered_frac < 0.03


def test_no_word_is_announced_while_the_letters_are_unclear():
    grid, _, sheet, corners = make()
    pipe = Pipeline(WORDS)
    real_score = pipe.reader.score
    pipe.reader.score = lambda glyphs, holes=None: 0.6 * real_score(glyphs, holes)   # weak matches
    run_static(pipe, sheet, corners, 40, cell_px=36, roll=20)
    assert pipe.state == READ and pipe.unclear and pipe.unclear_readings >= 1
    assert pipe.results == [] and pipe.canvas is None        # nothing announced, nothing drawn

    pipe.reader.score = real_score                            # the letters become clear
    run_static(pipe, sheet, corners, 25, cell_px=36, roll=20)
    assert pipe.state == TRACK and not pipe.unclear
    assert pipe.reading.rows_as_text() == grid
    assert {r.word for r in pipe.results if r.found} == set(HIDDEN)


def test_canvas_is_redrawn_only_when_results_change():
    cfg = Config()
    from tests.test_search import GRID, reading_of
    pipe = Pipeline(["CAT"], cfg)
    pipe.cell_map = CellMap(5, 5, cfg.cell)
    pipe._set_results(solve(reading_of(GRID), ["CAT"], cfg))
    first = pipe.canvas
    assert first[:, :, 3].max() == 255
    pipe._set_results(solve(reading_of(GRID), ["CAT"], cfg))
    assert pipe.canvas is first                               # same results -> same object
    pipe._set_results(solve(reading_of(GRID), ["DOG"], cfg))
    assert pipe.canvas is not first and pipe.canvas[:, :, 3].max() == 0


def test_pictures_of_different_sizes_do_not_break_tracking():
    """An image folder can mix sizes; the second picture must be solved too."""
    pipe = Pipeline(WORDS)
    grid_a, _, sheet_a, corners_a = make(8, 8)
    run_static(pipe, sheet_a, corners_a, 25, cell_px=44)
    assert pipe.state == TRACK and pipe.reading.rows_as_text() == grid_a

    grid_b, _, sheet_b, corners_b = make(16, 16)
    for i in range(25):
        frame, _ = frame_of(sheet_b, corners_b, i, cell_px=34)
        pipe.process(cv2.resize(frame, (960, 540)))          # another frame size
    assert pipe.state == TRACK
    assert pipe.reading.rows_as_text() == grid_b
