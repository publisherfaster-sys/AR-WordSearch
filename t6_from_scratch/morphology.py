"""Morphology and connected components labelling (NumPy only)."""
import numpy as np


def _extreme(img, kernel, op, outside):
    """min / max of the pixels covered by the kernel, for all pixels at once.

    Instead of visiting pixels, the whole image is shifted once per kernel
    element and the shifted copies are combined.
    """
    kernel = np.asarray(kernel) > 0
    kh, kw = kernel.shape
    ay, ax = kh // 2, kw // 2                         # anchor = kernel centre
    h, w = img.shape
    padded = np.full((h + kh - 1, w + kw - 1), outside, img.dtype)
    padded[ay:ay + h, ax:ax + w] = img
    out = None
    for dy, dx in np.argwhere(kernel):
        shifted = padded[dy:dy + h, dx:dx + w]
        out = shifted.copy() if out is None else op(out, shifted, out=out)
    return out


def erode(img, kernel):
    """Darkest pixel under the kernel: white shapes shrink."""
    return _extreme(img, kernel, np.minimum, 255)


def dilate(img, kernel):
    """Brightest pixel under the kernel: white shapes grow."""
    return _extreme(img, kernel, np.maximum, 0)


def opening(img, kernel):
    """Erode, then dilate: removes white details smaller than the kernel."""
    return dilate(erode(img, kernel), kernel)


def closing(img, kernel):
    """Dilate, then erode: fills dark gaps smaller than the kernel."""
    return erode(dilate(img, kernel), kernel)


def connected_components(binary, connectivity=8):
    """Label the white regions. Returns (n, labels); label 0 is the background.

    Run-based two-pass algorithm:
      pass 1: cut every row into runs of white pixels; a run that touches a run
              of the previous row is joined with it (union-find),
      pass 2: every run gets the final number of its set.
    """
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    mask = np.asarray(binary) > 0
    h, w = mask.shape
    edges = np.diff(np.pad(mask, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    rows, starts = np.nonzero(edges == 1)
    _, ends = np.nonzero(edges == -1)                 # exclusive
    first = np.searchsorted(rows, np.arange(h + 1))   # runs of row r: first[r]..first[r+1]

    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]             # path halving
            i = parent[i]
        return i

    reach = 1 if connectivity == 8 else 0             # diagonal contact counts for 8
    for r in range(1, h):
        a, a_end = first[r - 1], first[r]
        b, b_end = first[r], first[r + 1]
        while a < a_end and b < b_end:
            if starts[a] < ends[b] + reach and starts[b] < ends[a] + reach:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
            if ends[a] < ends[b]:                     # advance the run that ends first
                a += 1
            else:
                b += 1

    labels = np.zeros((h, w), np.int32)
    number = {}
    for i, (r, s, e) in enumerate(zip(rows, starts, ends)):
        labels[r, s:e] = number.setdefault(find(i), len(number) + 1)
    return len(number) + 1, labels


def component_stats(n, labels):
    """(n, 5) array: x, y, width, height, area - like connectedComponentsWithStats."""
    ys, xs = np.indices(labels.shape)
    flat = labels.ravel()
    area = np.bincount(flat, minlength=n)
    lo = np.full((n, 2), np.iinfo(np.int64).max)
    hi = np.full((n, 2), -1)
    for k, coord in enumerate((xs.ravel(), ys.ravel())):
        np.minimum.at(lo[:, k], flat, coord)
        np.maximum.at(hi[:, k], flat, coord)
    return np.column_stack([lo, hi - lo + 1, area])
