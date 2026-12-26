"""T3 - letter reader."""
import cv2
import numpy as np
import pytest

from ar_wordsearch.letters import (LETTERS, NORM, LetterReader, _unit_rows, count_holes,
                                   normalize_glyph)

pytest.importorskip("PIL")
from tools.make_templates import render_letter, simulate_camera  # noqa: E402
from tools.synth import find_font  # noqa: E402

READER = LetterReader()


def test_templates_cover_alphabet_with_enough_fonts():
    fonts = {name.split("@")[0] for name in READER.fonts}
    assert len(fonts) >= 4
    assert READER.glyphs.shape[1:] == (26, NORM, NORM)


def test_score_is_template_matching_ncc():
    """The matrix product used by the reader equals cv2.matchTemplate (TM_CCOEFF_NORMED)."""
    a = READER.glyphs[0, 0]
    for b in (READER.glyphs[0, 0], READER.glyphs[3, 7], READER.glyphs[5, 14]):
        expected = cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0]
        ours = (_unit_rows(a.reshape(1, -1)) @ _unit_rows(b.reshape(1, -1)).T).item()
        assert abs(expected - ours) < 1e-3


def test_normalize_glyph_keeps_thin_letters_thin():
    wide = np.zeros((60, 60), np.uint8)
    wide[10:50, 10:50] = 255
    thin = np.zeros((60, 60), np.uint8)
    thin[10:50, 28:33] = 255
    def width(g):
        return int((g.max(axis=0) > 127).sum())
    assert width(normalize_glyph(wide)) >= 22
    assert 6 <= width(normalize_glyph(thin)) <= 16


def test_count_holes():
    path = find_font("arialbd.ttf")
    holes = {ch: count_holes(normalize_glyph(render_letter(ch, path))) for ch in "ABCDOQPR"}
    assert holes == {"A": 1, "B": 2, "C": 0, "D": 1, "O": 1, "Q": 1, "P": 1, "R": 1}


@pytest.mark.parametrize("font", ["trebucbd.ttf", "segoeuib.ttf", "georgiab.ttf"])
def test_reads_fonts_that_are_not_in_the_templates(font):
    """Fonts outside the template set, at a near and at a far simulated distance."""
    assert not any(name.startswith(font) for name in READER.fonts)
    path = find_font(font)
    for height, needed in ((28, 25), (14, 23)):
        glyphs = np.stack([simulate_camera(render_letter(ch, path), height) for ch in LETTERS])
        holes = np.array([count_holes(g) for g in glyphs])
        best = READER.score(glyphs, holes).argmax(axis=1)
        assert int((best == np.arange(26)).sum()) >= needed


def test_reading_has_three_candidates_and_unknown_cells():
    from ar_wordsearch.letters import reading_from_scores
    scores = np.random.default_rng(0).random((2, 3, 26)).astype(np.float32)
    present = np.ones((2, 3), bool)
    present[1, 2] = False
    reading = reading_from_scores(scores, present)
    assert reading.cands.shape == (2, 3, 3) and reading.letters[1, 2] == "?"
    assert np.all(reading.cand_scores[..., 0] >= reading.cand_scores[..., 1])
    assert reading.letters[0, 0] == LETTERS[int(scores[0, 0].argmax())]
