"""Homography estimation: normalised DLT and RANSAC (NumPy only)."""
import numpy as np


def apply_homography(H, points):
    """Map (n,2) points: append 1, multiply by H, divide by the third value."""
    points = np.asarray(points, np.float64).reshape(-1, 2)
    q = np.column_stack([points, np.ones(len(points))]) @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[:, :2] / q[:, 2:3]


def normalization_matrix(points):
    """Similarity T: centroid -> (0,0), mean distance to it -> sqrt(2).

    Without it the matrix A mixes values around 1 with products of pixel
    coordinates around 10^6, and the SVD loses precision.
    """
    centre = points.mean(axis=0)
    dist = np.linalg.norm(points - centre, axis=1).mean()
    if dist < 1e-12:
        raise ValueError("all points are identical")
    s = np.sqrt(2.0) / dist
    return np.array([[s, 0, -s * centre[0]], [0, s, -s * centre[1]], [0, 0, 1.0]])


def dlt_homography(src, dst):
    """Homography H with dst ~ H * src from n >= 4 point pairs.

    From u = (h1.p)/(h3.p) and v = (h2.p)/(h3.p), every pair gives two linear
    equations in the 9 entries of H:
        h1.p - u (h3.p) = 0        h2.p - v (h3.p) = 0
    They are stacked in A (2n x 9). The unit vector h that minimises |A h| is
    the right singular vector of the smallest singular value.
    """
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    if len(src) != len(dst) or len(src) < 4:
        raise ValueError("at least 4 point pairs are required")
    Ts, Td = normalization_matrix(src), normalization_matrix(dst)
    p, q = apply_homography(Ts, src), apply_homography(Td, dst)

    x, y, u, v = p[:, 0], p[:, 1], q[:, 0], q[:, 1]
    one, zero = np.ones_like(x), np.zeros_like(x)
    A = np.empty((2 * len(p), 9))
    A[0::2] = np.column_stack([x, y, one, zero, zero, zero, -u * x, -u * y, -u])
    A[1::2] = np.column_stack([zero, zero, zero, x, y, one, -v * x, -v * y, -v])

    _, s, Vt = np.linalg.svd(A)
    if s[7] < 1e-9 * s[0]:                 # rank < 8: e.g. collinear points
        raise ValueError("degenerate point configuration")
    H = np.linalg.inv(Td) @ Vt[-1].reshape(3, 3) @ Ts      # undo the normalisation
    if abs(H[2, 2]) < 1e-12:
        raise ValueError("degenerate homography")
    return H / H[2, 2]


def ransac_homography(src, dst, threshold=3.0, confidence=0.995, max_iters=2000, seed=0):
    """Homography that tolerates wrong pairs. Returns (H, inlier mask).

    Repeat: take 4 random pairs, compute H, count the pairs whose reprojection
    error is below `threshold`. Keep the H with the most inliers and finally
    fit it again to ALL its inliers. The number of iterations adapts to the
    inlier ratio w seen so far: N = log(1 - confidence) / log(1 - w^4).
    """
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    rng = np.random.default_rng(seed)
    n = len(src)
    best = np.zeros(n, bool)
    needed, i = max_iters, 0

    def inliers_of(H):
        err = np.linalg.norm(apply_homography(H, src) - dst, axis=1)
        return np.nan_to_num(err, nan=np.inf) < threshold

    while i < min(needed, max_iters):
        i += 1
        pick = rng.choice(n, 4, replace=False)
        try:
            mask = inliers_of(dlt_homography(src[pick], dst[pick]))
        except (ValueError, np.linalg.LinAlgError):
            continue                       # collinear sample
        if mask.sum() > best.sum():
            best = mask
            p_good = min(mask.mean() ** 4, 1 - 1e-12)
            needed = np.log(1 - confidence) / np.log(1 - p_good)
    if best.sum() < 4:
        return None, best

    for _ in range(3):                     # refit on the inliers, update them, repeat
        H = dlt_homography(src[best], dst[best])
        mask = inliers_of(H)
        if mask.sum() < 4 or np.array_equal(mask, best):
            break
        best = mask
    return H, best
