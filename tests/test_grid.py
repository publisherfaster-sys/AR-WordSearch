"""T2 - corners, cell map, detection, rejection."""
import cv2
import numpy as np
import pytest

from ar_wordsearch import grid as G
from ar_wordsearch.config import Config

pytest.importorskip("PIL")
from tools import synth  # noqa: E402

WORDS = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "EDGE"]


def scene(rows=12, cols=12, lines=False, pad=0.0, **pose):
    grid, _ = synth.make_puzzle(rows, cols, WORDS, seed=rows * 31 + cols)
    sheet, corners = synth.render_sheet(grid, WORDS, lines=lines, pad=pad)
    H = synth.pose_homography(corners, 60, **pose)
    frame = synth.render_scene(sheet, H, light=0.3, noise=3)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (640, 360), interpolation=cv2.INTER_AREA)
    return gray, small, synth.project_points(corners, H)


def test_order_corners_is_clockwise_from_top_left():
    pts = np.float32([[100, 10], [10, 12], [12, 90], [105, 95]])
    ordered = G.order_corners(pts)
    assert ordered.tolist() == [[10, 12], [100, 10], [105, 95], [12, 90]]
    # same result whatever the input order is
    assert G.order_corners(pts[[2, 0, 3, 1]]).tolist() == ordered.tolist()


def test_align_corners():
    ref = np.float32([[0, 0], [10, 0], [10, 10], [0, 10]])
    shifted, k, dist = G.align_corners(np.roll(ref, 1, axis=0), ref)
    assert k == 1 and dist == 0 and shifted.tolist() == ref.tolist()


def test_cell_map_neighbours_and_centres():
    cells = G.CellMap(8, 10, 40)
    assert len(cells.neighbours(0, 0)) == 3
    assert len(cells.neighbours(0, 5)) == 5
    assert len(cells.neighbours(4, 5)) == 8 and (3, 4) in cells.neighbours(4, 5)
    assert cells.centre(0, 0) == (20.0, 20.0)
    # centres through the inverse homography of a pure shift
    H_inv = np.array([[1, 0, 100], [0, 1, 50], [0, 0, 1]], np.float64)
    assert np.allclose(cells.centres_image(H_inv)[2, 3], [100 + 140, 50 + 100])


@pytest.mark.parametrize("rows,cols,pose", [
    (12, 12, dict(cell_px=38, yaw=20, pitch=-15, roll=10)),
    (8, 8, dict(cell_px=52, yaw=-25, pitch=10, roll=-110)),
    (16, 16, dict(cell_px=32, yaw=5, pitch=20, roll=175)),
    (9, 14, dict(cell_px=36, yaw=-10, pitch=-10, roll=60)),
])
def test_detects_size_and_corners(rows, cols, pose):
    gray, small, truth = scene(rows, cols, **pose)
    det = G.detect_grid(gray, small, Config())
    assert det is not None
    assert sorted((det.rows, det.cols)) == sorted((rows, cols))
    _, _, error = G.align_corners(det.corners, truth)
    assert error < 3.0                              # pixels, 1280x720 frame


def test_grid_with_cell_lines_and_padded_frame():
    gray, small, _ = scene(10, 10, lines=True, cell_px=40, yaw=10, roll=20)
    det = G.detect_grid(gray, small, Config())
    assert det is not None and (det.rows, det.cols) == (10, 10)
    gray, small, truth = scene(11, 11, pad=0.2, cell_px=40, pitch=15, roll=-30)
    det = G.detect_grid(gray, small, Config())
    assert det is not None and (det.rows, det.cols) == (11, 11)
    assert G.align_corners(det.corners, truth)[2] < 3.0   # cell area, not the printed frame


def test_rejects_frames_without_a_grid():
    cfg = Config()
    desk = cv2.cvtColor(synth.make_background(), cv2.COLOR_BGR2GRAY)
    assert G.detect_grid(desk, cv2.resize(desk, (640, 360)), cfg) is None
    page = synth.render_text_page()
    H = synth.pose_homography(np.float32([[0, 0], [900, 0], [900, 1200], [0, 1200]]), 60,
                              cell_px=30, yaw=15, roll=10)
    frame = cv2.cvtColor(synth.render_scene(page, H, noise=3), cv2.COLOR_BGR2GRAY)
    assert G.detect_grid(frame, cv2.resize(frame, (640, 360)), cfg) is None


def test_warp_rotation_matches_corner_roll():
    """Rolling the corners by k equals rotating the warped image by k * 90 degrees."""
    gray, small, _ = scene(8, 10, cell_px=44, yaw=10, roll=15)
    det = G.detect_grid(gray, small, Config())
    H, _ = G.grid_homography(det.corners, det.rows, det.cols, 40)
    base = G.warp_grid(gray, H, det.rows, det.cols, 40)
    H1, _ = G.grid_homography(np.roll(det.corners, -1, axis=0), det.cols, det.rows, 40)
    rolled = G.warp_grid(gray, H1, det.cols, det.rows, 40)
    diff = np.abs(np.rot90(base, 1).astype(int) - rolled.astype(int))
    assert np.median(diff) <= 2
