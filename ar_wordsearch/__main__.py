"""Application entry point.

    python -m ar_wordsearch --source 0 --words words.txt

Keys:  q / Esc quit   space pause   s snapshot   d debug   r reset   m mirror
       n next path (--free)
"""
import argparse
import json
import os
import sys
import time

import cv2

from .config import Config
from .pipeline import Pipeline
from .search import load_words
from .video import VideoSource

WINDOW = "AR Word Search Solver"


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="ar_wordsearch", description="Real-time AR word search solver")
    p.add_argument("--source", default="0",
                   help="camera index (0), video file / stream URL, image folder or image file")
    p.add_argument("--words", required=True, help="text file with one word per line")
    p.add_argument("--free", action="store_true",
                   help="words may bend: every next letter is any neighbour (key n: next path)")
    p.add_argument("--mirror", action="store_true",
                   help="flip the frame horizontally (for webcams that mirror the image)")
    p.add_argument("--debug", action="store_true", help="start in debug mode (key: d)")
    p.add_argument("--width", type=int, default=1280, help="working frame width")
    p.add_argument("--hold", type=int, default=40, help="frames per picture for image sources")
    p.add_argument("--loop", action="store_true", help="repeat a video file / image folder")
    p.add_argument("--record", metavar="FILE.mp4", help="save the output video")
    p.add_argument("--stats", metavar="FILE.json", help="save the measurements at exit")
    p.add_argument("--snapshots", default="snapshots", help="folder for snapshots (key: s)")
    p.add_argument("--no-display", action="store_true", help="run without a window")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = no limit)")
    return p.parse_args(argv)


def save_snapshot(folder, raw, shown):
    os.makedirs(folder, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
    cv2.imwrite(os.path.join(folder, f"snap_{stamp}_raw.png"), raw)
    cv2.imwrite(os.path.join(folder, f"snap_{stamp}_ar.png"), shown)
    print(f"snapshot saved: {folder}/snap_{stamp}_*.png")


def main(argv=None):
    args = parse_args(argv)
    try:
        words = load_words(args.words)
    except OSError as e:
        sys.exit(f"cannot read the words file: {e}")
    if not words:
        sys.exit("the words file is empty")
    try:
        source = VideoSource(args.source, width=args.width, hold=args.hold, loop=args.loop)
    except IOError as e:
        sys.exit(str(e))

    cfg = Config(frame_width=args.width)
    pipeline = Pipeline(words, cfg, debug=args.debug, free=args.free)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")   # consoles without Arabic letters
    print(f"{len(words)} words: {', '.join(words)}")
    print("keys: q/Esc quit | space pause | s snapshot | d debug | r reset | m mirror")

    show = not args.no_display
    if show:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WINDOW, 1280, 720)
    writer = None
    mirror = args.mirror
    paused = False
    raw = shown = None

    try:
        while True:
            if not paused:
                ok, frame = source.read()
                if not ok:
                    break
                if mirror:
                    frame = cv2.flip(frame, 1)
                raw = frame.copy()
                shown = pipeline.process(frame)
                if args.record:
                    if writer is None:
                        h, w = shown.shape[:2]
                        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"),
                                                 30.0, (w, h))
                    writer.write(shown)
                if args.max_frames and pipeline.frame_idx >= args.max_frames:
                    break
            if not show:
                continue

            cv2.imshow(WINDOW, shown)
            key = cv2.waitKey(30 if paused else 1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
            elif key == ord("s") and raw is not None:
                save_snapshot(args.snapshots, raw, shown)
            elif key == ord("d"):
                pipeline.debug = not pipeline.debug
            elif key == ord("r"):
                pipeline.reset()
            elif key == ord("n"):
                pipeline.next_path()
            elif key == ord("m"):
                mirror = not mirror
                pipeline.reset()
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break                              # window closed with the mouse
    except KeyboardInterrupt:
        pass
    finally:
        source.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    stats = pipeline.stats()
    found = [w["word"] + ("?" if w["doubtful"] else "") for w in stats["words"] if w["found"]]
    print(f"frames: {stats['frames']}   median FPS: {stats['median_fps']}   "
          f"full detections: {100 * stats['full_detection_ratio']:.1f}% of frames")
    if stats["words"]:
        print(f"found {len(found)}/{len(stats['words'])}: {', '.join(found)}")
    if args.stats:
        with open(args.stats, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
        print(f"stats saved: {args.stats}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
