"""The two example sheets handed out with the project description.

Their published solutions show 8 of the 9 words found and ROBOT missing.
"""
from pathlib import Path

import cv2
import pytest

from ar_wordsearch.pipeline import TRACK, Pipeline
from ar_wordsearch.search import load_words

EXAMPLES = Path(__file__).resolve().parent.parent / "data" / "examples"
GRID_1 = ["ELSBKQGBCN", "NGCHCERNBS", "DHDUUSRBSS", "MBHEBRMNEJ", "CAMERAROEN",
          "PERDTESIJL", "IRVRTFDSSS", "XUILGLDIRW", "EXICSBTVGP", "LFVRRENROC"]
GRID_2 = ["MQLEXVGIOCAH", "TOADICWPNOAQ", "UXNSCLYBGRZB", "SLIVFATGXNLS",
          "YOLSJVMKSECP", "NFWPSEZEORVU", "FFZFRKGVRXQL", "GLEXIPSDIADE",
          "CDNBSISREISN", "KDLJRJTYORGR", "IEDTZADWZPHE", "KREXMFILTERK"]


def solve_picture(pipe, name, frames=25):
    image = cv2.imread(str(EXAMPLES / name))
    assert image is not None, name
    for _ in range(frames):
        pipe.process(image.copy())
    return pipe


@pytest.mark.parametrize("name, grid", [("example_1.png", GRID_1), ("example_2.jpg", GRID_2)])
def test_example_sheet_is_read_and_solved(name, grid):
    pipe = solve_picture(Pipeline(load_words(str(EXAMPLES / "words.txt"))), name)
    assert pipe.state == TRACK
    assert pipe.reading.rows_as_text() == grid
    found = {r.word for r in pipe.results if r.found}
    assert found == {"CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE"}
    assert not any(r.doubtful for r in pipe.results)


def test_both_examples_one_after_the_other_like_an_image_folder():
    pipe = Pipeline(load_words(str(EXAMPLES / "words.txt")))
    solve_picture(pipe, "example_1.png")
    assert pipe.reading.rows_as_text() == GRID_1
    solve_picture(pipe, "example_2.jpg")                     # another size, another sheet
    assert pipe.state == TRACK and pipe.reading.rows_as_text() == GRID_2
