"""T1 - preprocessing: denoising, thresholding, lighting normalisation.

Everything here is classical image processing with OpenCV / NumPy.
"""
import cv2
import numpy as np


def to_gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# --------------------------------------------------------------------------
# Noise removal (compared in experiments/exp_filters.py)
# --------------------------------------------------------------------------
def denoise(gray, method="gaussian", k=5):
    if method == "none":
        return gray
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (k, k), 0)
    if method == "median":
        return cv2.medianBlur(gray, k)
    if method == "bilateral":
        # edge preserving: averages only pixels with a similar intensity
        return cv2.bilateralFilter(gray, k, 40, k)
    raise ValueError(f"unknown filter: {method}")


def psnr(a, b):
    """Peak signal-to-noise ratio in dB between two 8-bit images."""
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


# --------------------------------------------------------------------------
# Synthetic degradations (used by the experiments and the tests)
# --------------------------------------------------------------------------
def add_gaussian_noise(img, sigma, rng=None):
    rng = rng or np.random.default_rng(0)
    noisy = img.astype(np.float32) + rng.normal(0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper(img, amount, rng=None):
    rng = rng or np.random.default_rng(0)
    out = img.copy()
    r = rng.random(img.shape[:2])
    out[r < amount / 2] = 0
    out[r > 1 - amount / 2] = 255
    return out


def motion_blur(img, length, angle_deg=0.0):
    """Blur along a line: simulates the camera/sheet moving during exposure."""
    length = max(1, int(length))
    if length == 1:
        return img.copy()
    kernel = np.zeros((length, length), np.float32)
    c = (length - 1) / 2.0
    a = np.deg2rad(angle_deg)
    dx, dy = np.cos(a) * c, np.sin(a) * c
    p0 = (int(round(c - dx)), int(round(c - dy)))
    p1 = (int(round(c + dx)), int(round(c + dy)))
    cv2.line(kernel, p0, p1, 1.0, 1)
    kernel /= kernel.sum()
    return cv2.filter2D(img, -1, kernel)


def uneven_lighting(img, strength=0.5, angle_deg=0.0):
    """Multiply by a linear ramp: one side stays bright, the other darkens."""
    h, w = img.shape[:2]
    a = np.deg2rad(angle_deg)
    xs, ys = np.meshgrid(np.linspace(-0.5, 0.5, w), np.linspace(-0.5, 0.5, h))
    ramp = 1.0 - strength * (0.5 + xs * np.cos(a) + ys * np.sin(a))
    ramp = np.clip(ramp, 0.05, 1.0).astype(np.float32)
    if img.ndim == 3:
        ramp = ramp[:, :, None]
    return np.clip(img.astype(np.float32) * ramp, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Lighting normalisation and thresholding
# --------------------------------------------------------------------------
def normalize_background(gray, ksize):
    """Divide the image by its background so the paper becomes uniformly white.

    A grayscale closing (dilate then erode) with a kernel larger than the
    stroke width removes the dark letters and leaves only the paper
    brightness, including shadows and gradients.
    """
    ksize = max(3, int(ksize) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    return cv2.divide(gray, background, scale=255)


def apply_clahe(gray, clip=2.0, tiles=8):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(gray)


def binarize(gray, method="bgnorm", block=41, c=12):
    """Return a binary image where ink is 255 and paper is 0."""
    block = max(3, int(block) | 1)
    if method == "otsu":
        _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        return out
    if method == "adaptive":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, block, c)
    if method == "clahe":
        _, out = cv2.threshold(apply_clahe(gray), 0, 255,
                               cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        return out
    if method == "bgnorm":
        norm = normalize_background(gray, block // 2)
        t, _ = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        t = float(np.clip(t, 120, 225))   # keep Otsu away from extreme values
        return ((norm < t) * 255).astype(np.uint8)
    raise ValueError(f"unknown threshold method: {method}")


def sharpness(gray):
    """Variance of the Laplacian: drops sharply under motion blur."""
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())
