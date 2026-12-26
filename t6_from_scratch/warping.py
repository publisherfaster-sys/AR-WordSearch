"""Perspective warp by inverse mapping + bilinear interpolation (NumPy only)."""
import numpy as np


def bilinear_sample(img, x, y, border=0.0):
    """Values of `img` at real-valued positions (x, y arrays of one shape).

    Each value is the average of the 4 surrounding pixels, weighted by how
    close they are. Neighbours outside the image count as `border`.
    """
    h, w = img.shape[:2]
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    out = np.zeros(x.shape + img.shape[2:], np.float64)
    for dy, wy in ((0, 1 - fy), (1, fy)):          # the 4 neighbours, not the pixels
        for dx, wx in ((0, 1 - fx), (1, fx)):
            xi, yi = x0 + dx, y0 + dy
            inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            value = np.full(out.shape, float(border))
            value[inside] = img[yi[inside].astype(np.intp), xi[inside].astype(np.intp)]
            weight = wx * wy
            out += value * (weight[..., None] if img.ndim == 3 else weight)
    return out


def warp_perspective(img, H, size, border=0.0):
    """Same convention as cv2.warpPerspective: H maps source -> output.

    We go backwards: for every OUTPUT pixel, H^-1 tells where it comes from in
    the source. Going forwards would leave holes and overlaps in the output.
    """
    w, h = size
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    M = np.linalg.inv(np.asarray(H, np.float64))
    d = M[2, 0] * xs + M[2, 1] * ys + M[2, 2]
    valid = np.abs(d) > 1e-12
    d = np.where(valid, d, 1.0)
    sx = np.where(valid, (M[0, 0] * xs + M[0, 1] * ys + M[0, 2]) / d, -1e6)
    sy = np.where(valid, (M[1, 0] * xs + M[1, 1] * ys + M[1, 2]) / d, -1e6)
    out = bilinear_sample(img, sx, sy, border)
    if img.dtype == np.uint8:
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return out.astype(img.dtype)
