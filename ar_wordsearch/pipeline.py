"""T4/T5 - the state machine that connects every stage.

    SEARCH -> LOCK -> READ -> TRACK -> LOST -> SEARCH

SEARCH  look for a grid in every frame (full detection)
LOCK    the same grid must be detected in a few consecutive frames
READ    read the letters in several sharp frames and vote, choose the
        orientation by the number of words found, search the words
TRACK   follow the sheet with optical flow; full detection only once every
        `redetect_every` frames; draw the AR overlay
LOST    tracking failed: clear everything, then go back to SEARCH
"""
from dataclasses import replace

import cv2
import numpy as np

from .arabic import ArabicReader, is_arabic
from .config import Config, arabic_config
from .freepath import solve_free
from .grid import CellMap, align_corners, detect_grid, grid_homography, warp_grid
from .letters import LetterReader, reading_from_scores
from .occlusion import OcclusionMonitor
from .overlay import build_canvas, draw_debug, draw_status_bar, project_overlay
from .preprocess import sharpness
from .search import solve
from .tracker import GridTracker, PoseSmoother
from .video import FpsMeter, StageTimer

SEARCH, LOCK, READ, TRACK, LOST = "SEARCH", "LOCK", "READ", "TRACK", "LOST"
STATES = (SEARCH, LOCK, READ, TRACK, LOST)


class Pipeline:
    def __init__(self, words, cfg=None, reader=None, debug=False, free=False):
        self.cfg = cfg or Config()
        self.words = list(words)
        self.solve = solve_free if free else solve      # B2: bent words
        if reader is None:
            # the language of the word list chooses the reader (B1)
            arabic = any(is_arabic(w) for w in self.words)
            if arabic:
                self.cfg = arabic_config(self.cfg)
            reader = (ArabicReader if arabic else LetterReader)(cfg=self.cfg)
        self.reader = reader
        self.debug = debug
        self.tracker = GridTracker(self.cfg)
        self.smoother = PoseSmoother(self.cfg)
        self.occlusion = OcclusionMonitor(self.cfg)
        self.timer = StageTimer()
        self.fps = FpsMeter()
        # statistics for the report
        self.frame_idx = 0
        self.detect_calls = 0
        self.state_frames = {s: 0 for s in STATES}
        self.reproj_errors = []        # tracked corners vs freshly detected corners (px)
        self.searches = 0
        self.unclear_readings = 0      # readings refused because the letters were unclear
        self._shape = None             # size of the last frame
        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        """Forget the current sheet and start searching again (key: r)."""
        self.state = SEARCH
        self.corners = None            # (4,2) full-resolution image coordinates
        self.rows = self.cols = 0
        self.lock_hits = self.lock_miss = self.read_miss = 0
        self.acc4 = self.cnt4 = None   # votes for the 4 possible orientations
        self.acc = self.cnt = None     # votes of the chosen orientation
        self.votes = 0
        self.best_sharp = 0.0
        self.unclear = False           # the last reading was refused (letters unclear)
        self.reading = None
        self.results = []
        self._results_key = None
        self.canvas = None
        self.cell_map = None
        self.covered = None
        self.covered_frac = 0.0
        self.gone = self.miss = self.since_detect = self.redetects = 0
        self.lost_left = 0
        self.lost_reason = ""
        self.track_info = None
        self.smoother.reset()

    # ------------------------------------------------------------------
    def process(self, frame):
        """Process one BGR frame and return it with the overlay drawn on it."""
        cfg = self.cfg
        self.fps.tick()
        self.frame_idx += 1
        self.state_frames[self.state] += 1
        with self.timer.stage("pre"):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if gray.shape != self._shape:
                # A picture of another size (image folders): nothing learned on
                # the previous frame is valid, and optical flow needs equal sizes.
                if self._shape is not None:
                    self.reset()
                self._shape = gray.shape
            self.scale = min(1.0, cfg.detect_width / float(gray.shape[1]))
            if self.scale < 1.0:
                small = cv2.resize(gray, (cfg.detect_width, int(round(gray.shape[0] * self.scale))),
                                   interpolation=cv2.INTER_AREA)
            else:
                small = gray

        if self.state == SEARCH:
            self._search(gray, small)
        elif self.state == LOCK:
            self._lock(gray, small)
        elif self.state == READ:
            self._read(gray, small)
        elif self.state == TRACK:
            self._track(gray, small)
        else:
            self._lost()

        with self.timer.stage("draw"):
            return self._draw(frame)

    # ------------------------------------------------------------------
    def _detect(self, gray, small):
        with self.timer.stage("detect"):
            self.detect_calls += 1
            return detect_grid(gray, small, self.cfg)

    def _aligned(self, det, reference):
        """Detected corners in the same order as `reference` (+ rows, cols, distance)."""
        corners, k, dist = align_corners(det.corners, reference)
        rows, cols = (det.rows, det.cols) if k % 2 == 0 else (det.cols, det.rows)
        return corners, rows, cols, dist

    def _search(self, gray, small):
        det = self._detect(gray, small)
        if det is not None:
            self.corners, self.rows, self.cols = det.corners, det.rows, det.cols
            self.lock_hits, self.lock_miss = 1, 0
            self.state = LOCK

    def _lock(self, gray, small):
        det = self._detect(gray, small)
        if det is None:
            self.lock_miss += 1
            if self.lock_miss > 3:
                self.reset()
            return
        corners, rows, cols, dist = self._aligned(det, self.corners)
        same = (rows, cols) == (self.rows, self.cols) and dist < self.cfg.lock_motion_px
        self.lock_hits = self.lock_hits + 1 if same else 1
        self.lock_miss = 0
        self.corners, self.rows, self.cols = corners, rows, cols
        if self.lock_hits >= self.cfg.lock_frames:
            self.acc4 = [None] * 4
            self.cnt4 = [None] * 4
            self.votes, self.best_sharp, self.read_miss = 0, 0.0, 0
            self.state = READ

    # ------------------------------------------------------------------
    def _read(self, gray, small):
        cfg = self.cfg
        det = self._detect(gray, small)
        if det is None:
            self.read_miss += 1
            if self.read_miss > 6:
                self.reset()
            return
        corners, rows, cols, dist = self._aligned(det, self.corners)
        if (rows, cols) != (self.rows, self.cols) or dist > 3 * cfg.lock_motion_px:
            # another grid, or the sheet jumped: lock again
            self.corners, self.rows, self.cols = corners, rows, cols
            self.lock_hits, self.state = 1, LOCK
            return
        self.corners = corners

        with self.timer.stage("read"):
            H, _ = grid_homography(corners, rows, cols, cfg.cell)
            warp = warp_grid(gray, H, rows, cols, cfg.cell)
            sharp = sharpness(warp)
            self.best_sharp = max(self.best_sharp, sharp)
            if sharp < cfg.sharp_ratio * self.best_sharp:
                return                             # motion blur: this frame does not vote
            glyphs, present, holes = self.reader.extract(warp, rows, cols, cfg.cell)
            for k in range(4):                     # the 4 possible rotations of the sheet
                g, seen, feat = self.reader.rotate(glyphs, present, holes, k)
                seen = seen.astype(np.float32)
                scores = self.reader.score(g, feat) * seen[..., None]
                if self.acc4[k] is None:
                    self.acc4[k], self.cnt4[k] = scores, seen
                else:
                    self.acc4[k] += scores
                    self.cnt4[k] += seen
            self.votes += 1
        if self.votes >= cfg.read_votes:
            self._finish_reading(gray, small)

    def _voted_reading(self, acc, cnt):
        """Letters decided by the votes of several frames."""
        scores = acc / np.maximum(cnt, 1.0)[..., None]
        return reading_from_scores(scores, cnt >= max(1.0, 0.5 * float(cnt.max())),
                                   self.reader.alphabet)

    def _finish_reading(self, gray, small):
        cfg = self.cfg
        best = None
        for k in range(4):
            reading = self._voted_reading(self.acc4[k], self.cnt4[k])
            results = self.solve(reading, self.words, cfg)
            exact = sum(r.found and not r.doubtful for r in results)
            doubt = sum(r.doubtful for r in results)
            # orientation = the one in which the search finds the most words;
            # the confidence only breaks ties
            key = (2 * exact + doubt, float(reading.conf.mean()))
            if best is None or key > best[0]:
                best = (key, k, reading, results)
        _, k, reading, results = best
        self.searches += 1

        # Guard against announcing words that are not there: when many cells are
        # uncertain (sheet too far, out of focus, not capital letters) the grid of
        # letters is mostly a guess, so nothing is announced and the vote restarts.
        self.unclear = float(np.mean(reading.conf < cfg.low_conf)) > cfg.max_unclear
        if self.unclear:
            self.unclear_readings += 1
            self.acc4, self.cnt4 = [None] * 4, [None] * 4
            self.votes = 0
            return

        # make corner 0 the top-left corner of the puzzle in reading orientation
        self.corners = np.roll(self.corners, -k, axis=0)
        if k % 2:
            self.rows, self.cols = self.cols, self.rows
        self.acc, self.cnt = self.acc4[k], self.cnt4[k]
        self.acc4 = self.cnt4 = None
        self.reading = reading
        self.cell_map = CellMap(self.rows, self.cols, cfg.cell)
        self._set_results(results)

        self.tracker.init(small, self.corners * self.scale)
        self.occlusion.set_reference(gray, self.corners, self.rows, self.cols)
        self.covered, self.covered_frac = None, 0.0
        self.gone = self.miss = self.since_detect = self.redetects = 0
        self.smoother.reset()
        self.state = TRACK

    def _set_results(self, results):
        """Redraw the overlay layer only when the results really changed."""
        key = tuple(r.key() for r in results)
        if key != self._results_key:
            self.results, self._results_key = results, key
            self.canvas = build_canvas(self.cell_map, results, self.cfg)

    def next_path(self):
        """B2, key n: show the next path of every word that has several."""
        results = [replace(r, shown=(r.shown + 1) % len(r.matches)) if r.free and r.matches else r
                   for r in self.results]
        if results:
            self._set_results(results)

    # ------------------------------------------------------------------
    def _track(self, gray, small):
        cfg = self.cfg
        with self.timer.stage("track"):
            tr = self.tracker.update(small)
        self.track_info = tr
        if not tr.ok:
            return self._lose(tr.reason)
        corners = tr.corners / self.scale

        # occasional full detection: corrects drift, measures the projection error
        fresh = False
        self.since_detect += 1
        if self.since_detect >= cfg.redetect_every:
            self.since_detect = 0
            det = self._detect(gray, small)
            if det is not None:
                found, rows, cols, dist = self._aligned(det, corners)
                size = float(np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1).mean())
                if (rows, cols) == (self.rows, self.cols) and dist < 0.08 * size + 4:
                    self.reproj_errors.append(dist)
                    self.tracker.correct(found * self.scale)
                    corners, fresh, self.miss = found, True, 0
                    self.redetects += 1
                elif dist > 0.25 * size:
                    self.miss += 1                 # a grid is visible somewhere else
            if self.miss >= 3:
                return self._lose("another grid")

        with self.timer.stage("occlusion"):
            self.covered, self.covered_frac = self.occlusion.update(gray, corners)
        self.gone = self.gone + 1 if self.covered_frac > cfg.gone_fraction else 0
        if self.gone >= cfg.gone_frames:
            return self._lose("sheet covered or replaced")
        self.corners = corners

        if fresh and self.redetects % cfg.verify_every == 0 and self.covered_frac < 0.3:
            self._verify(gray)

    def _verify(self, gray):
        """Re-read while tracking: adds votes and notices a replaced sheet."""
        cfg = self.cfg
        with self.timer.stage("read"):
            H, _ = grid_homography(self.corners, self.rows, self.cols, cfg.cell)
            warp = warp_grid(gray, H, self.rows, self.cols, cfg.cell)
            sharp = sharpness(warp)
            self.best_sharp = max(sharp, 0.98 * self.best_sharp)
            if sharp < cfg.sharp_ratio * self.best_sharp:
                return
            glyphs, present, holes = self.reader.extract(warp, self.rows, self.cols, cfg.cell)
            scores = self.reader.score(glyphs, holes)
            visible = present & ~self.covered
            known = visible & (self.cnt > 0)
            voted = self.acc.argmax(axis=-1)
            if known.sum() >= 10 and np.mean(scores.argmax(axis=-1)[known] != voted[known]) > 0.5:
                return self._lose("sheet replaced")
            self.acc += scores * visible[..., None]
            self.cnt += visible
            reading = self._voted_reading(self.acc, self.cnt)
            changed = not np.array_equal(reading.letters, self.reading.letters)
            self.reading = reading
            if changed:                            # search again only if a letter changed
                self.searches += 1
                self._set_results(self.solve(reading, self.words, cfg))

    def _lose(self, reason):
        self.state = LOST
        self.lost_reason = reason
        self.lost_left = self.cfg.lost_hold
        self.canvas = None
        self.results = []
        self._results_key = None

    def _lost(self):
        self.lost_left -= 1
        if self.lost_left <= 0:
            self.reset()

    # ------------------------------------------------------------------
    def _draw(self, frame):
        cfg = self.cfg
        shown = None
        if self.state == TRACK and self.canvas is not None:
            shown = self.smoother.update(self.corners)     # temporal smoothing of the pose
            _, H_inv = grid_homography(shown, self.rows, self.cols, cfg.cell)
            project_overlay(frame, self.canvas, H_inv, self.covered, cfg.opacity)
        if self.debug:
            self._draw_debug(frame, shown)
        message = {SEARCH: "show the puzzle to the camera", LOCK: "hold still...",
                   READ: ("letters not clear - move closer" if self.unclear
                          else f"reading {self.votes}/{cfg.read_votes}"),
                   LOST: f"lost: {self.lost_reason}"}.get(self.state, "")
        draw_status_bar(frame, self.state, self.fps.fps, self.results, message)
        return frame

    def _draw_debug(self, frame, shown):
        corners = shown if shown is not None else self.corners
        centres = reading = points = None
        if corners is not None and self.state in (LOCK, READ, TRACK) and self.rows:
            _, H_inv = grid_homography(corners, self.rows, self.cols, self.cfg.cell)
            centres = CellMap(self.rows, self.cols, self.cfg.cell).centres_image(H_inv)
            reading = self.reading if self.state == TRACK else None
        if self.state == TRACK:
            points = self.tracker.pts / self.scale
        last = self.timer.last
        lines = [f"state {self.state}  frame {self.frame_idx}  grid {self.rows}x{self.cols}",
                 "ms  " + "  ".join(f"{k} {last[k]:.1f}" for k in
                                    ("pre", "detect", "track", "read", "occlusion", "draw") if k in last),
                 f"full detections {100.0 * self.detect_calls / max(1, self.frame_idx):.0f}% of frames"]
        if self.state == TRACK and self.track_info is not None and self.track_info.ok:
            lines.append(f"track: {self.track_info.inliers} inliers  err {self.track_info.error:.2f}px"
                         f"  covered {100 * self.covered_frac:.0f}%")
        if self.reproj_errors:
            lines.append(f"corner reprojection error {self.reproj_errors[-1]:.2f}px "
                         f"(mean {np.mean(self.reproj_errors):.2f})")
        draw_debug(frame, corners if self.state != SEARCH else None, centres, reading,
                   self.covered if self.state == TRACK else None, points, lines)

    # ------------------------------------------------------------------
    def stats(self):
        """Numbers for the report (JSON friendly)."""
        return {
            "frames": self.frame_idx,
            "median_fps": round(self.fps.median_fps(), 2),
            "stage_ms_mean": {k: round(v, 2) for k, v in self.timer.mean().items()},
            "full_detection_ratio": round(self.detect_calls / max(1, self.frame_idx), 4),
            "state_frames": dict(self.state_frames),
            "searches": self.searches,
            "unclear_readings": self.unclear_readings,
            "corner_reprojection_error_px": {
                "mean": round(float(np.mean(self.reproj_errors)), 3) if self.reproj_errors else None,
                "max": round(float(np.max(self.reproj_errors)), 3) if self.reproj_errors else None,
                "samples": len(self.reproj_errors)},
            "grid": [self.rows, self.cols],
            "letters": self.reading.rows_as_text() if self.reading is not None else None,
            "words": [{"word": r.word, "found": r.found, "doubtful": r.doubtful,
                       "start": list(r.matches[0].start) if r.matches else None,
                       "direction": list(r.matches[0].direction)
                       if r.matches and r.matches[0].direction else None,
                       "cells": [list(c) for c in r.matches[0].cells] if r.matches else None,
                       "occurrences": len(r.matches)} for r in self.results],
        }
