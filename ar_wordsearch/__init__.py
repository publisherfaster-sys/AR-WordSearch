"""Real-Time AR Word Search Solver (classical computer vision only).

Pipeline (each stage feeds the next one):
    T1 video.py / preprocess.py  -> frames, timing, denoising, thresholding
    T2 grid.py                   -> grid frame, perspective warp, rows/cols, cell map
    T3 letters.py / search.py    -> template matching reader, 8-direction search
    T4 tracker.py / pipeline.py  -> LK tracking, state machine, voting
    T5 overlay.py / __main__.py  -> AR projection, status bar, application
"""

__version__ = "1.0.0"
