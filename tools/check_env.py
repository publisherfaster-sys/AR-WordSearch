"""Check that this laptop can run the project.

    python tools/check_env.py            (libraries only)
    python tools/check_env.py --camera 0 (also opens the camera for 2 seconds)
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", default=None, help="camera index to test, e.g. 0")
    args = p.parse_args()

    print("Python :", sys.version.split()[0], "-", sys.executable)
    try:
        import numpy
        import cv2
    except ImportError as e:
        sys.exit(f"MISSING LIBRARY: {e}\nRun setup.bat (Windows) or setup.sh (Linux/macOS).")
    print("NumPy  :", numpy.__version__)
    print("OpenCV :", cv2.__version__)

    from ar_wordsearch.letters import LetterReader
    reader = LetterReader()
    fonts = sorted({name.split("@")[0] for name in reader.fonts})
    print(f"Templates: {len(fonts)} fonts x 26 letters OK")

    if args.camera is not None:
        from ar_wordsearch.video import VideoSource
        try:
            src = VideoSource(args.camera)
        except IOError as e:
            sys.exit(f"CAMERA PROBLEM: {e}")
        n, t0, shape = 0, time.perf_counter(), None
        while time.perf_counter() - t0 < 2.0:
            ok, frame = src.read()
            if not ok:
                break
            n, shape = n + 1, frame.shape
        src.release()
        if n == 0:
            sys.exit("CAMERA PROBLEM: the camera opened but returned no frames")
        print(f"Camera {args.camera}: {shape[1]}x{shape[0]}, about {n / 2.0:.0f} FPS")
    print("Everything is ready.")


if __name__ == "__main__":
    main()
