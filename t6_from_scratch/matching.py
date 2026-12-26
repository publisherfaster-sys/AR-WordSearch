"""Template matching with normalised cross-correlation (NumPy only)."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def window_sums(img, h, w):
    """Sum of every h x w window, from an integral image (4 look-ups each)."""
    S = np.zeros((img.shape[0] + 1, img.shape[1] + 1))
    S[1:, 1:] = img.cumsum(axis=0).cumsum(axis=1)
    return S[h:, w:] - S[:-h, w:] - S[h:, :-w] + S[:-h, :-w]


def match_ncc(img, template):
    """Score map in [-1, 1], equal to cv2.matchTemplate(TM_CCOEFF_NORMED).

        NCC = sum((I - mean I)(T - mean T)) / sqrt(sum (I - mean I)^2 * sum (T - mean T)^2)

    Subtracting the mean cancels a brightness offset and dividing by the norms
    cancels a contrast gain, so NCC(a*I + b, T) = NCC(I, T) for a > 0.
    """
    img = np.asarray(img, np.float64)
    t = np.asarray(template, np.float64)
    h, w = t.shape
    t = t - t.mean()
    t_energy = (t ** 2).sum()

    # sum(T') = 0, so sum((I - mean I) T') = sum(I T'): no per-window mean needed
    windows = sliding_window_view(img, (h, w))
    cross = np.stack([np.tensordot(row, t, axes=2) for row in windows])

    total = window_sums(img, h, w)
    energy = window_sums(img ** 2, h, w) - total ** 2 / (h * w)    # sum (I - mean I)^2
    flat = energy < 1e-6 * h * w                                   # window without contrast
    out = cross / np.sqrt(np.where(flat, 1.0, energy) * max(t_energy, 1e-12))
    out[flat] = 0.0
    return np.clip(out, -1.0, 1.0)


def ncc(a, b):
    """NCC of two images of the same size (one cell against one template)."""
    a = np.asarray(a, np.float64) - np.mean(a)
    b = np.asarray(b, np.float64) - np.mean(b)
    den = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / den) if den > 1e-12 else 0.0
