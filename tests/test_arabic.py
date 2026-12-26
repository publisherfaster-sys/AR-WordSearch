"""B1 - Arabic letters."""
import numpy as np
import pytest

from ar_wordsearch.arabic import (ARABIC, EXPECTED_DOTS, ArabicReader, count_dots, letter_forms,
                                  normalize_word, text_mask)
from ar_wordsearch.pipeline import TRACK, Pipeline
from ar_wordsearch.search import load_words
from tools import synth

WORDS = ["كاميرا", "مرشح", "ضباب", "شبكه", "تتبع", "زاويه"]


def disc(r, *centres):
    y, x = np.mgrid[:40, :40]
    return np.any([(x - cx) ** 2 + (y - cy) ** 2 <= r * r for cx, cy in centres], axis=0)


def test_alphabet_and_word_normalisation(tmp_path):
    assert len(ARABIC) == 28 == len(set(ARABIC))
    assert normalize_word("إضَاءة") == "اضاءه"
    f = tmp_path / "w.txt"
    f.write_text("صورة\nزاوية\n", encoding="utf-8")
    assert load_words(str(f)) == ["صوره", "زاويه"]


def test_dot_counting_with_joined_dots():
    size = 40
    assert count_dots([], size) == 0
    assert count_dots([disc(4, (20, 20))], size) == 1
    assert count_dots([disc(4, (10, 20)), disc(4, (25, 20))], size) == 2
    assert count_dots([disc(4, (15, 20), (23, 20))], size) == 2                 # joined pair
    assert count_dots([disc(4, (15, 20), (23, 20)), disc(4, (19, 8))], size) == 3


def test_same_body_is_decided_by_the_dots():
    reader = ArabicReader()
    beh = reader.glyphs[0, ARABIC.index("ب")][None]
    for dots, want in (((1, 0, 0.4), "ب"), ((2, 0, -0.4), "ت"), ((3, 0, -0.4), "ث")):
        assert ARABIC[reader.score(beh, np.float32([dots])).argmax()] == want


def test_rotation_turns_the_dot_position():
    glyphs, present = np.zeros((2, 3, 32, 32), np.uint8), np.ones((2, 3), bool)
    f = np.zeros((2, 3, 3), np.float32)
    f[0, 2] = (1, 0.5, 0)                                    # dot on the right
    _, _, turned = ArabicReader.rotate(glyphs, present, f, 1)
    assert turned.shape == (3, 2, 3) and turned[0, 0].tolist() == [1, 0, -0.5]   # now above


def test_joined_forms_and_status_text():
    assert letter_forms("شبكه") == [1, 2, 2, 3]
    assert letter_forms("دار") == [0, 0, 0]
    assert text_mask("شبكه", 34).max() > 200


@pytest.mark.parametrize("roll", [10, 190])
def test_arabic_sheet_is_solved(roll):
    absent = "حاسوب"
    grid, placed = synth.make_puzzle(9, 9, WORDS, seed=2, letters=ARABIC)
    sheet, corners = synth.render_sheet(grid, WORDS + [absent], font="arialbd.ttf")
    H = synth.pose_homography(corners, 60, cell_px=48, yaw=8, pitch=-6, roll=roll)
    pipe = Pipeline(WORDS + [absent])
    for i in range(20):
        pipe.process(synth.render_scene(sheet, H, light=0.3, noise=3, seed=i))
    assert pipe.state == TRACK
    text = pipe.reading.rows_as_text()
    assert np.mean([a == b for x, y in zip(text, grid) for a, b in zip(x, y)]) > 0.95
    found = {r.word: r for r in pipe.results}
    for word in WORDS:
        assert found[word].found and placed[word] in [m.cells for m in found[word].matches]
    assert not found[absent].found


def test_dots_table_matches_the_alphabet():
    assert EXPECTED_DOTS[ARABIC.index("ث")] == 3 and EXPECTED_DOTS[ARABIC.index("ح")] == 0
