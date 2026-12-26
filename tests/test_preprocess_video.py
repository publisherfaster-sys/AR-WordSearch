"""T1 - preprocessing helpers and the video source."""
import cv2
import numpy as np

from ar_wordsearch import preprocess as P
from ar_wordsearch.video import FpsMeter, StageTimer, VideoSource


def page():
    img = np.full((200, 300), 230, np.uint8)
    cv2.putText(img, "ABC", (40, 130), cv2.FONT_HERSHEY_SIMPLEX, 3, 20, 8)
    return img


def test_psnr():
    img = page()
    assert P.psnr(img, img) == float("inf")
    assert 15 < P.psnr(img, P.add_gaussian_noise(img, 20)) < 30


def test_filters_improve_noisy_image():
    img = page()
    noisy = P.add_gaussian_noise(img, 20)
    for method in ("gaussian", "median", "bilateral"):
        assert P.psnr(img, P.denoise(noisy, method)) > P.psnr(img, noisy)


def test_binarize_survives_uneven_lighting():
    img = page()
    truth = P.binarize(img, "otsu") > 0
    dark = P.uneven_lighting(img, 0.8)
    def error(method):
        return np.mean((P.binarize(dark, method) > 0) != truth)
    assert set(np.unique(P.binarize(dark, "adaptive"))) <= {0, 255}
    assert error("bgnorm") < 0.02
    assert error("otsu") > 5 * error("bgnorm")     # a global threshold fails here


def test_motion_blur_lowers_sharpness():
    img = page()
    assert P.sharpness(P.motion_blur(img, 15)) < 0.5 * P.sharpness(img)


def test_video_source_image_folder(tmp_path):
    for i in range(2):
        cv2.imwrite(str(tmp_path / f"img{i}.png"), np.full((900, 1600, 3), 50 * (i + 1), np.uint8))
    src = VideoSource(str(tmp_path), width=1280, hold=3)
    frames = []
    while True:
        ok, frame = src.read()
        if not ok:
            break
        frames.append(frame)
    assert len(frames) == 6 and frames[0].shape == (720, 1280, 3)
    assert frames[0][0, 0, 0] == 50 and frames[3][0, 0, 0] == 100
    single = VideoSource(str(tmp_path / "img0.png"), hold=2)
    assert single.read()[0] and single.read()[0] and not single.read()[0]


def test_timers():
    fps, timer = FpsMeter(), StageTimer()
    for _ in range(5):
        fps.tick()
        with timer.stage("x"):
            pass
    assert fps.median_fps() > 0 and "x" in timer.mean()
