"""B2 - free-path words (Wasla style): the next letter is ANY of the 8 neighbours.

    python -m ar_wordsearch --source 0 --words words.txt --free

The words are stored in a Trie and the paths are found with backtracking.

    python -m pytest -q tests/test_freepath.py
    python experiments/exp_freepath.py
"""
from .search import DIRECTIONS, Match, WordResult

END = "$"          # key that marks "a word ends here"; its value is the word


def build_trie(words):
    """Put all the words in one tree of nested dictionaries.

    CAT and CAR share the branch C -> A:
        {"C": {"A": {"T": {"$": "CAT"}, "R": {"$": "CAR"}}}}

    For every word: start at the root, walk down one dictionary per letter
    (create it when missing), and store the word under END at the last one.
    """
    root = {}
    for word in words:
        node = root
        for letter in word:
            node = node.setdefault(letter, {})
        node[END] = word
    return root


def find_paths(grid, trie):
    """Every path of every word, found with backtracking.

    grid: list of rows, grid[r][c] is one letter.
    Returns {word: [path, ...]}, a path is [(row, col), ...] from the first
    letter to the last one. A path never uses a cell twice.

    From every cell, the recursive function visit(r, c, node):
      1. returns if the letter of the cell is not in `node`: no word continues
         like this. This is the pruning that makes the search fast;
      2. goes down to node[letter] and adds the cell to the path;
      3. if END is in the new node, stores a COPY of the path;
      4. visits the neighbours that are inside the grid and not in the path;
      5. removes the cell from the path again (backtracking).
    """
    rows, cols = len(grid), len(grid[0])
    found, path = {}, []

    def visit(r, c, node):
        node = node.get(grid[r][c])
        if node is None:
            return
        path.append((r, c))
        if END in node:
            found.setdefault(node[END], []).append(list(path))
        for dr, dc in DIRECTIONS:
            cell = (r + dr, c + dc)
            if 0 <= cell[0] < rows and 0 <= cell[1] < cols and cell not in path:
                visit(*cell, node)
        path.pop()

    for r in range(rows):
        for c in range(cols):
            visit(r, c, trie)
    return found


def solve_free(reading, words, cfg=None):
    """Same interface as search.solve, so the pipeline can use either one.

    Only exact letters are used: with free paths a word has so many possible
    paths that replacing uncertain letters would "find" absent words.
    """
    paths = find_paths([list(row) for row in reading.letters], build_trie(words))
    results = []
    for word in words:
        found = paths.get(word, [])
        results.append(WordResult(word, found=bool(found), free=True,
                                  matches=[Match(p[0], None, list(p)) for p in found]))
    return results
