"""T3 - search engine."""
import numpy as np

from ar_wordsearch.config import Config
from ar_wordsearch.letters import LETTERS, reading_from_scores
from ar_wordsearch.search import DIRECTIONS, find_exact, load_words, solve


def reading_of(rows, second=None, conf=0.95):
    """A Reading for a grid given as strings. `second` = {(r, c): (letter, score)}
    gives a cell a close runner-up candidate."""
    scores = np.zeros((len(rows), len(rows[0]), 26), np.float32)
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            scores[r, c, LETTERS.index(ch)] = conf
    for (r, c), (ch, score) in (second or {}).items():
        scores[r, c, LETTERS.index(ch)] = score
    return reading_from_scores(scores, np.ones(scores.shape[:2], bool))


GRID = ["CATXX",
        "XOXXX",
        "XXDXX",
        "LEVEL",
        "TACXX"]


def test_all_eight_directions():
    for dr, dc in DIRECTIONS:
        grid = [["X"] * 7 for _ in range(7)]
        for i, ch in enumerate("ABCD"):
            grid[3 + dr * i][3 + dc * i] = ch
        matches = find_exact(grid, "ABCD")
        assert len(matches) == 1
        assert matches[0].start == (3, 3) and matches[0].direction == (dr, dc)
        assert matches[0].cells[-1] == (3 + 3 * dr, 3 + 3 * dc)


def test_found_absent_and_cells():
    res = {r.word: r for r in solve(reading_of(GRID), ["CAT", "COD", "DOG"])}
    assert res["CAT"].found and res["CAT"].matches[0].cells == [(0, 0), (0, 1), (0, 2)]
    assert res["COD"].found and res["COD"].matches[0].direction == (1, 1)   # diagonal
    assert not res["DOG"].found and res["DOG"].matches == []


def test_reversed_word_and_repeated_word():
    res = {r.word: r for r in solve(reading_of(GRID), ["CAT"])}
    # CAT appears left-to-right in row 0 and right-to-left in row 4
    assert len(res["CAT"].matches) == 2
    assert {m.direction for m in res["CAT"].matches} == {(0, 1), (0, -1)}


def test_palindrome_reported_once():
    res = solve(reading_of(GRID), ["LEVEL"])[0]
    assert res.found and len(res.matches) == 1


def test_crossing_words_share_a_cell():
    res = {r.word: r for r in solve(reading_of(GRID), ["CAT", "COD"])}
    assert set(res["CAT"].matches[0].cells) & set(res["COD"].matches[0].cells) == {(0, 0)}


def test_tolerant_search_uses_a_close_candidate():
    rows = ["QUEEN", "XXXXX", "XXXXX", "XXXXX", "XXXXX"]
    rows[0] = "OUEEN"                              # Q was read as O ...
    reading = reading_of(rows, second={(0, 0): ("Q", 0.93)})   # ... but Q is a close second
    res = solve(reading, ["QUEEN"])[0]
    assert res.found and res.doubtful
    assert res.matches[0].substitutions == [((0, 0), "O", "Q")]


def test_tolerant_search_does_not_invent_words():
    rows = ["OUEEN", "XXXXX", "XXXXX", "XXXXX", "XXXXX"]
    # Q is not among the candidates of the confident cell (0, 0)
    assert not solve(reading_of(rows), ["QUEEN"])[0].found
    # a far runner-up is not accepted either
    far = reading_of(rows, second={(0, 0): ("Q", 0.40)})
    assert not solve(far, ["QUEEN"])[0].found
    # short words never use substitutions
    short = reading_of(["OAT", "XXX", "XXX"], second={(0, 0): ("C", 0.94)})
    assert not solve(short, ["CAT"], Config())[0].found


def test_load_words(tmp_path):
    f = tmp_path / "words.txt"
    f.write_text("camera\n\n  Pixel \n# comment\nCAMERA\n", encoding="utf-8")
    assert load_words(str(f)) == ["CAMERA", "PIXEL"]
