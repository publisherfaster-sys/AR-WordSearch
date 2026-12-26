"""T3 - word search engine: exact search in 8 directions + tolerant search."""
from dataclasses import dataclass, field

from .arabic import normalize_word

# (d_row, d_col): E, SE, S, SW, W, NW, N, NE
DIRECTIONS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
DIRECTION_NAMES = {(0, 1): "E", (1, 1): "SE", (1, 0): "S", (1, -1): "SW",
                   (0, -1): "W", (-1, -1): "NW", (-1, 0): "N", (-1, 1): "NE"}
UNKNOWN = "?"


@dataclass
class Match:
    start: tuple                 # (row, col) of the first letter
    direction: tuple             # (d_row, d_col)
    cells: list                  # [(row, col), ...] first letter -> last letter
    substitutions: list = field(default_factory=list)   # [(cell, read, used), ...]


@dataclass
class WordResult:
    word: str
    found: bool = False
    doubtful: bool = False       # found only by the tolerant search
    matches: list = field(default_factory=list)
    free: bool = False           # B2: the matches are bent paths, one is shown at a time
    shown: int = 0               # B2: index of the shown path (key n)

    def key(self):
        """Hashable summary, used to know when the overlay must be redrawn."""
        return (self.word, self.found, self.doubtful, self.shown,
                tuple(tuple(m.cells) for m in self.matches))


def load_words(path):
    """One word per line. Blank lines and lines starting with # are ignored."""
    words = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            word = normalize_word("".join(ch for ch in line.strip().upper() if not ch.isspace()))
            if word and not word.startswith("#") and word not in words:
                words.append(word)
    return words


def _paths(rows, cols, length):
    """Every straight run of `length` cells inside the grid, in 8 directions."""
    directions = DIRECTIONS if length > 1 else [(0, 1)]
    for r in range(rows):
        for c in range(cols):
            for dr, dc in directions:
                er, ec = r + dr * (length - 1), c + dc * (length - 1)
                if 0 <= er < rows and 0 <= ec < cols:
                    yield (r, c), (dr, dc), [(r + dr * i, c + dc * i) for i in range(length)]


def find_exact(grid, word):
    """All exact occurrences of a word.

    A palindrome is found twice on the same cells (once per direction); it is
    reported once. A word that really appears twice is reported twice.
    """
    rows, cols = len(grid), len(grid[0])
    matches, seen = [], set()
    for start, direction, cells in _paths(rows, cols, len(word)):
        if all(grid[r][c] == ch for (r, c), ch in zip(cells, word)):
            key = frozenset(cells)
            if key not in seen:
                seen.add(key)
                matches.append(Match(start, direction, cells))
    return matches


def find_tolerant(grid, word, reading, cfg):
    """Best occurrence when up to 1-2 uncertain cells are replaced.

    A cell may be replaced only if
      * the needed letter is one of its three candidates, and
      * the cell is uncertain: low confidence, or the needed letter scored
        almost as high as the letter that was read,
    which keeps words that are not in the grid from being "found".
    """
    n = len(word)
    allowed = 0 if n < 4 else (1 if n < 7 else cfg.max_substitutions)
    if allowed == 0:
        return None
    rows, cols = len(grid), len(grid[0])
    best, best_cost = None, None
    for start, direction, cells in _paths(rows, cols, n):
        subs, cost = [], 0.0
        for (r, c), ch in zip(cells, word):
            read = grid[r][c]
            if read == ch:
                continue
            if len(subs) == allowed:
                subs = None
                break
            if read == UNKNOWN:                    # nothing could be read here
                subs.append(((r, c), read, ch))
                cost += 0.5
                continue
            cands = list(reading.cands[r, c])
            if ch not in cands:
                subs = None
                break
            gap = float(reading.cand_scores[r, c, 0] - reading.cand_scores[r, c, cands.index(ch)])
            uncertain = reading.conf[r, c] < cfg.low_conf or gap < cfg.close_margin
            if not uncertain or gap > 2 * cfg.close_margin:
                subs = None
                break
            subs.append(((r, c), read, ch))
            cost += gap
        if subs:
            if best is None or cost < best_cost:
                best, best_cost = Match(start, direction, cells, subs), cost
    return best


def solve(reading, words, cfg=None):
    """Search every word. Returns a list of WordResult in the order of `words`."""
    from .config import Config
    cfg = cfg or Config()
    grid = [list(row) for row in reading.letters]
    results = []
    for word in words:
        res = WordResult(word)
        matches = find_exact(grid, word)
        if matches:
            res.found, res.matches = True, matches
        else:
            match = find_tolerant(grid, word, reading, cfg)
            if match is not None:
                res.found, res.doubtful, res.matches = True, True, [match]
        results.append(res)
    return results
