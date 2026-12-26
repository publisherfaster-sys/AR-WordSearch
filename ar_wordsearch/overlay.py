"""T5 - AR overlay: coloured lines drawn on the sheet, status bar, debug view."""
import cv2
import numpy as np

from .arabic import draw_text, is_arabic, text_mask

# one colour per word (BGR)
PALETTE = [(40, 150, 255), (80, 200, 80), (240, 150, 50), (70, 70, 235), (200, 90, 200),
           (210, 200, 50), (40, 215, 240), (170, 120, 255), (150, 160, 30), (60, 110, 180)]
MISSING = (140, 140, 140)
STATE_COLOURS = {"SEARCH": (0, 200, 255), "LOCK": (255, 200, 0), "READ": (255, 120, 255),
                 "TRACK": (80, 220, 80), "LOST": (60, 60, 240)}
FONT = cv2.FONT_HERSHEY_SIMPLEX
ARABIC_HEIGHT = 34                # letter picture height in the status bar (px)


def word_colour(index):
    return PALETTE[index % len(PALETTE)]


# --------------------------------------------------------------------------
# Overlay layer (drawn once, in the coordinates of the warped grid)
# --------------------------------------------------------------------------
def build_canvas(cell_map, results, cfg):
    """BGRA image of the size of the warped grid with one thick line per word.

    Every line goes through the centres of the word's cells, from the first to
    the last letter, with round ends. Words found "with doubt" are drawn as an
    outline only. This image is rebuilt only when the search results change.
    """
    h, w = cell_map.rows * cell_map.cell, cell_map.cols * cell_map.cell
    colour = np.zeros((h, w, 3), np.float32)
    alpha = np.zeros((h, w), np.float32)
    thick = max(3, int(cell_map.cell * cfg.line_width))
    marks = []
    for index, res in enumerate(results):
        if not res.found:
            continue
        for match in [res.matches[res.shown]] if res.free else res.matches:
            p0 = tuple(int(round(v)) for v in cell_map.centre(*match.cells[0]))
            p1 = tuple(int(round(v)) for v in cell_map.centre(*match.cells[-1]))
            layer = np.zeros((h, w), np.uint8)
            if res.free:                                            # B2: bent path
                pts = np.int32([np.round(cell_map.centre(*c)) for c in match.cells])
                cv2.polylines(layer, [pts.reshape(-1, 1, 2)], False, 255, thick, cv2.LINE_AA)
                if len(pts) == 1:
                    cv2.circle(layer, p0, thick // 2, 255, -1, cv2.LINE_AA)
                marks.append((match.cells, word_colour(index)))
            else:
                cv2.line(layer, p0, p1, 255, thick, cv2.LINE_AA)    # thick lines have round ends
            if res.doubtful:
                cv2.line(layer, p0, p1, 0, max(1, thick - 8), cv2.LINE_AA)
            a = layer.astype(np.float32) / 255.0
            # where two words cross, their colours are mixed
            mix = np.where(alpha > 0, 0.5, 1.0) * a
            colour = colour * (1 - mix[:, :, None]) + np.float32(word_colour(index)) * mix[:, :, None]
            alpha = np.maximum(alpha, a)
    for cells, ink in marks:
        _mark_direction(cell_map, cells, ink, colour, alpha)
    return np.dstack([colour, alpha * 255.0]).astype(np.uint8)


def _mark_direction(cell_map, cells, ink, colour, alpha):
    """B2: number 1 at the first letter, an arrow into the last one.

    Drawn in the corner of the cell, so the letters stay readable.
    """
    cell = cell_map.cell
    dark = tuple(0.35 * v for v in ink)
    layer = np.zeros(alpha.shape, np.uint8)
    x, y = cell_map.centre(*cells[0])
    cv2.circle(layer, (int(x - 0.3 * cell), int(y - 0.3 * cell)), int(0.19 * cell), 255, -1, cv2.LINE_AA)
    if len(cells) > 1:
        a, b = np.float32(cell_map.centre(*cells[-2])), np.float32(cell_map.centre(*cells[-1]))
        u = (b - a) / np.linalg.norm(b - a)
        side = np.float32([-u[1], u[0]])
        tip = b + 0.5 * cell * u
        head = np.int32(np.round([tip, tip - 0.28 * cell * u + 0.24 * cell * side,
                                  tip - 0.28 * cell * u - 0.24 * cell * side]))
        cv2.fillConvexPoly(layer, head, 255, cv2.LINE_AA)
    colour[layer > 0] = dark
    np.maximum(alpha, layer / 255.0, out=alpha)
    size = 0.011 * cell
    digit = np.zeros(alpha.shape, np.uint8)
    cv2.putText(digit, "1", (int(x - 0.3 * cell - 9 * size), int(y - 0.3 * cell + 10 * size)), FONT, size,
                255, 1, cv2.LINE_AA)
    colour[digit > 100] = 255


def project_overlay(frame, canvas, H_inv, covered=None, opacity=0.55):
    """Draw the canvas onto the camera frame through the inverse homography.

    covered: optional (rows, cols) bool mask; the lines are not drawn over
    cells hidden by a hand. Only the bounding box of the grid is processed.
    """
    fh, fw = frame.shape[:2]
    ch, cw = canvas.shape[:2]
    quad = cv2.perspectiveTransform(np.float32([[[0, 0], [cw, 0], [cw, ch], [0, ch]]]), H_inv)[0]
    if not np.isfinite(quad).all():
        return frame
    x0, y0 = np.floor(quad.min(axis=0)).astype(int)
    x1, y1 = np.ceil(quad.max(axis=0)).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, fw), min(y1, fh)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return frame

    if covered is not None and covered.any():
        canvas = canvas.copy()
        visible = cv2.resize((~covered).astype(np.uint8) * 255, (cw, ch),
                             interpolation=cv2.INTER_NEAREST)
        canvas[:, :, 3] = cv2.min(canvas[:, :, 3], visible)

    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    warped = cv2.warpPerspective(canvas, shift @ H_inv, (x1 - x0, y1 - y0),
                                 flags=cv2.INTER_LINEAR)
    weight = warped[:, :, 3].astype(np.float32) * (opacity / 255.0)
    roi = frame[y0:y1, x0:x1]
    frame[y0:y1, x0:x1] = cv2.blendLinear(roi, np.ascontiguousarray(warped[:, :, :3]),
                                          1.0 - weight, weight)
    return frame


# --------------------------------------------------------------------------
# Status bar
# --------------------------------------------------------------------------
def draw_status_bar(frame, state, fps, results, message=""):
    """Bar on the frame itself: state, FPS and the word list.

    Found words use the colour of their line, words found with doubt get a
    '?', missing words are grey and struck through.
    """
    h, w = frame.shape[:2]
    bar = 64
    frame[h - bar:h] = cv2.convertScaleAbs(frame[h - bar:h], alpha=0.25)
    colour = STATE_COLOURS.get(state, (255, 255, 255))
    cv2.putText(frame, state, (12, h - bar + 26), FONT, 0.8, colour, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS {fps:4.1f}", (12, h - 12), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    x, y, scale = 150, h - bar + 24, 0.6
    if not results and message:
        cv2.putText(frame, message, (x, y), FONT, scale, (220, 220, 220), 1, cv2.LINE_AA)
    for index, res in enumerate(results):
        text = res.word + ("?" if res.doubtful else "")
        (tw, th), _ = cv2.getTextSize(text, FONT, scale, 2)
        if res.free and len(res.matches) > 1:      # which path is shown (key n)
            text += f" {res.shown + 1}/{len(res.matches)}"
            (tw, th), _ = cv2.getTextSize(text, FONT, scale, 2)
        arabic = is_arabic(text)
        if arabic:
            tw = text_mask(res.word, ARABIC_HEIGHT).shape[1] + (16 if res.doubtful else 0)
        if x + tw > w - 10:
            x, y = 150, y + 28
        ink = word_colour(index) if res.found else MISSING
        if arabic:
            if res.doubtful:                       # the '?' goes to the left end
                cv2.putText(frame, "?", (x, y), FONT, scale, ink, 2, cv2.LINE_AA)
            draw_text(frame, res.word, (x + (16 if res.doubtful else 0), y), ARABIC_HEIGHT, ink)
        else:
            cv2.putText(frame, text, (x, y), FONT, scale, ink, 2 if res.found else 1, cv2.LINE_AA)
        if not res.found:
            cv2.line(frame, (x, y - th // 2), (x + tw, y - th // 2), MISSING, 1, cv2.LINE_AA)
        x += tw + 22
    return frame


# --------------------------------------------------------------------------
# Debug view
# --------------------------------------------------------------------------
def draw_debug(frame, corners=None, centres=None, reading=None, covered=None,
               points=None, lines=()):
    if corners is not None:
        c = np.int32(np.round(corners))
        cv2.polylines(frame, [c.reshape(-1, 1, 2)], True, (0, 255, 255), 2, cv2.LINE_AA)
        for i, p in enumerate(c):                  # corner order: 0 = top-left of the puzzle
            cv2.circle(frame, tuple(p), 6, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(frame, str(i), (p[0] + 8, p[1] - 8), FONT, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    if points is not None:
        for p in points.reshape(-1, 2):
            cv2.circle(frame, (int(p[0]), int(p[1])), 2, (255, 255, 0), -1)
    if centres is not None:
        rows, cols = centres.shape[:2]
        for r in range(rows):
            for c in range(cols):
                x, y = int(centres[r, c, 0]), int(centres[r, c, 1])
                if covered is not None and covered[r, c]:
                    cv2.drawMarker(frame, (x, y), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 8, 1)
                elif reading is not None:
                    conf = float(reading.conf[r, c])
                    col = (0, 200, 0) if conf >= 0.8 else ((0, 200, 255) if conf >= 0.65 else (0, 0, 255))
                    letter = str(reading.letters[r, c])
                    if is_arabic(letter):
                        draw_text(frame, letter, (x + 3, y - 3), 22, col)
                    else:
                        cv2.putText(frame, letter, (x + 3, y - 3), FONT, 0.4, col, 1, cv2.LINE_AA)
                else:
                    cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
    if lines:
        box_h, box_w = 20 * len(lines) + 10, min(frame.shape[1], 620)
        frame[:box_h, :box_w] = cv2.convertScaleAbs(frame[:box_h, :box_w], alpha=0.3)
    y = 20
    for text in lines:
        cv2.putText(frame, text, (8, y), FONT, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        y += 20
    return frame
