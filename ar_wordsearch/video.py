"""T1 - one video source class for camera / video file / image folder, plus timing."""
import os
import time
from collections import deque
from contextlib import contextmanager

import cv2
import numpy as np

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp")


class VideoSource:
    """Same interface for every kind of input: read() -> (ok, frame), release().

    source: camera index ("0"), a video file / stream URL, a folder of images,
            or a single image file.
    hold:   for images, how many times each picture is repeated so that the
            state machine has enough frames to lock, read and track.
    """

    def __init__(self, source, width=1280, height=720, hold=40, loop=False):
        self.width = width
        self.loop = loop
        self.hold = max(1, hold)
        self.cap = None
        self.images = []
        self._img_idx = 0
        self._img_count = 0
        self._img = None
        src = str(source)

        if src.isdigit():
            self.kind = "camera"
            self.cap = self._open_camera(int(src), width, height)
        elif os.path.isdir(src):
            self.kind = "images"
            self.images = sorted(os.path.join(src, f) for f in os.listdir(src)
                                 if f.lower().endswith(IMAGE_EXT))
            if not self.images:
                raise IOError(f"no images found in folder: {src}")
        elif src.lower().endswith(IMAGE_EXT):
            self.kind = "images"
            self.images = [src]
        else:
            self.kind = "video"
            self.cap = cv2.VideoCapture(src)
        if self.cap is not None and not self.cap.isOpened():
            raise IOError(f"cannot open video source: {source}")

    @staticmethod
    def _open_camera(index, width, height):
        cap = None
        if os.name == "nt":                       # DirectShow opens much faster on Windows
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = None
        if cap is None:
            cap = cv2.VideoCapture(index)
        # MJPG lets most webcams deliver 1280x720 at 30 FPS instead of ~10
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        return cap

    @property
    def is_live(self):
        return self.kind == "camera"

    def _fit(self, frame):
        h, w = frame.shape[:2]
        if w > self.width:
            s = self.width / w
            frame = cv2.resize(frame, (self.width, int(round(h * s))),
                               interpolation=cv2.INTER_AREA)
        return frame

    def read(self):
        if self.kind == "images":
            if self._img is None or self._img_count >= self.hold:
                if self._img is not None:
                    self._img_idx += 1
                if self._img_idx >= len(self.images):
                    if not self.loop:
                        return False, None
                    self._img_idx = 0
                img = cv2.imread(self.images[self._img_idx])
                if img is None:
                    raise IOError(f"cannot read image: {self.images[self._img_idx]}")
                self._img = self._fit(img)
                self._img_count = 0
            self._img_count += 1
            return True, self._img.copy()

        ok, frame = self.cap.read()
        if not ok and self.kind == "video" and self.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        if not ok or frame is None:
            return False, None
        return True, self._fit(frame)

    def release(self):
        if self.cap is not None:
            self.cap.release()


class FpsMeter:
    """Instant FPS (last 30 frames) and the median over the whole run."""

    def __init__(self):
        self.last = None
        self.recent = deque(maxlen=30)
        self.all = []

    def tick(self):
        now = time.perf_counter()
        if self.last is not None:
            dt = now - self.last
            self.recent.append(dt)
            self.all.append(dt)
        self.last = now

    @property
    def fps(self):
        return len(self.recent) / sum(self.recent) if self.recent else 0.0

    def median_fps(self):
        return float(1.0 / np.median(self.all)) if self.all else 0.0


class StageTimer:
    """Measures the time of each pipeline stage (milliseconds)."""

    def __init__(self):
        self.last = {}     # stage -> ms in the most recent frame that ran it
        self.total = {}    # stage -> accumulated ms
        self.count = {}    # stage -> number of runs

    @contextmanager
    def stage(self, name):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            ms = (time.perf_counter() - t0) * 1000.0
            self.last[name] = ms
            self.total[name] = self.total.get(name, 0.0) + ms
            self.count[name] = self.count.get(name, 0) + 1

    def mean(self):
        return {k: self.total[k] / self.count[k] for k in self.total}
