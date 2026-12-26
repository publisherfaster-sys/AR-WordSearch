"""T6 - the NumPy-only modules against known answers and against OpenCV."""
import pathlib

import cv2
import numpy as np
import pytest

from t6_from_scratch.compare import same_partition
from t6_from_scratch.homography import apply_homography, dlt_homography, ransac_homography
from t6_from_scratch.matching import match_ncc, ncc
from t6_from_scratch.morphology import (closing, component_stats, connected_components, dilate,
                                        erode, opening)
from t6_from_scratch.warping import warp_perspective

H_TRUE = np.array([[0.9, 0.2, 40], [-0.15, 1.1, 25], [2e-4, -1e-4, 1.0]])
RNG = np.random.default_rng(3)


def test_modules_do_not_use_opencv():
    folder = pathlib.Path(__file__).parent.parent / "t6_from_scratch"
    for name in ("homography", "warping", "matching", "morphology"):
        assert "import cv2" not in (folder / f"{name}.py").read_text(encoding="utf-8")


def test_dlt_recovers_a_known_homography():
    src = RNG.uniform(0, 1000, (20, 2))
    np.testing.assert_allclose(dlt_homography(src, apply_homography(H_TRUE, src)), H_TRUE, atol=1e-6)


def test_dlt_rejects_collinear_points():
    line = np.column_stack([np.arange(4.0), 2 * np.arange(4.0)])
    with pytest.raises(ValueError):
        dlt_homography(line, line)


def test_ransac_ignores_outliers():
    src = RNG.uniform(0, 1000, (100, 2))
    dst = apply_homography(H_TRUE, src)
    dst[:40] += RNG.uniform(50, 200, (40, 2))
    H, mask = ransac_homography(src, dst)
    assert not mask[:40].any() and mask[40:].all()
    np.testing.assert_allclose(H, H_TRUE, atol=1e-6)


@pytest.mark.parametrize("shape", [(90, 120), (90, 120, 3)])
def test_warp_matches_opencv(shape):
    img = cv2.GaussianBlur(RNG.integers(0, 256, shape, dtype=np.uint8), (5, 5), 0)
    mine = warp_perspective(img, H_TRUE, (150, 130)).astype(int)
    assert np.abs(mine - cv2.warpPerspective(img, H_TRUE, (150, 130)).astype(int)).mean() < 0.6
    np.testing.assert_array_equal(warp_perspective(img, np.eye(3), (120, 90)), img)


def test_ncc_matches_opencv_and_ignores_lighting():
    img = RNG.integers(0, 200, (60, 80), dtype=np.uint8)
    t = img[20:35, 30:50]
    score = match_ncc(img, t)
    np.testing.assert_allclose(score, cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED), atol=1e-3)
    assert np.unravel_index(score.argmax(), score.shape) == (20, 30)
    assert ncc(0.5 * t.astype(float) + 40, t) == pytest.approx(1.0)
    assert match_ncc(np.full((30, 30), 7), t[:10, :10]).max() == 0      # flat image


@pytest.mark.parametrize("k", [3, 5])
def test_morphology_equals_opencv(k):
    img = RNG.integers(0, 256, (50, 70), dtype=np.uint8)
    for shape in (cv2.MORPH_RECT, cv2.MORPH_CROSS, cv2.MORPH_ELLIPSE):
        kernel = cv2.getStructuringElement(shape, (k, k))
        for fn, op in ((erode, cv2.MORPH_ERODE), (dilate, cv2.MORPH_DILATE),
                       (opening, cv2.MORPH_OPEN), (closing, cv2.MORPH_CLOSE)):
            np.testing.assert_array_equal(fn(img, kernel), cv2.morphologyEx(img, op, kernel))


@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize("density", [0.0, 0.3, 0.55, 1.0])
def test_components_equal_opencv(connectivity, density):
    img = ((RNG.random((60, 90)) < density) * 255).astype(np.uint8)
    n, labels = connected_components(img, connectivity)
    n_cv, labels_cv = cv2.connectedComponents(img, connectivity=connectivity)
    assert n == n_cv and same_partition(labels, labels_cv)


def test_diagonal_pixels_and_stats():
    img = np.array([[1, 0], [0, 1]], np.uint8)
    assert connected_components(img, 4)[0] == 3 and connected_components(img, 8)[0] == 2
    n, labels = connected_components(np.pad(np.ones((2, 3), np.uint8), 1), 8)
    assert component_stats(n, labels)[1].tolist() == [1, 1, 3, 2, 6]
