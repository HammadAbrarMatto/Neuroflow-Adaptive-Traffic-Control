# vision/overlay.py
# ============================================================
# Drawing helpers for the NeuroFlow vision output video:
#   - draw_clean_boxes():   thin per-class boxes with small labels
#   - draw_incident_boxes(): red highlight around accidents / violations
#   - draw_stats_panel():   the table on the left side of the frame
# Everything scales with the frame height, so it looks the same on
# 720p, 1080p or 4K footage. OpenCV can't render emoji, so none are used.
# ============================================================

import cv2

# BGR colours
CLASS_COLORS = {
    "car":        (90, 200, 90),
    "motorcycle": (0, 165, 255),
    "bus":        (255, 150, 60),
    "truck":      (210, 100, 210),
}
WHITE = (255, 255, 255)
GRAY = (170, 170, 170)
RED = (90, 90, 255)
AMBER = (40, 190, 255)
GREEN = (130, 235, 130)
PANEL_BG = (24, 24, 28)
HEADER_BG = (58, 58, 66)

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _scale(frame):
    return max(0.5, frame.shape[0] / 1080.0)


def draw_clean_boxes(frame, items):
    """items: list of (bbox [x1,y1,x2,y2], class_name, confidence)."""
    s = _scale(frame)
    th = max(1, int(round(2 * s)))
    fs = 0.5 * s
    for bbox, name, conf in items:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        color = CLASS_COLORS.get(name, WHITE)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, th)
        label = f"{name} {int(conf * 100)}%"
        (tw, text_h), _ = cv2.getTextSize(label, FONT, fs, 1)
        top = max(0, y1 - text_h - 6)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 8, top + text_h + 6), color, -1)
        cv2.putText(frame, label, (x1 + 4, top + text_h + 1), FONT, fs, (20, 20, 20),
                    1, cv2.LINE_AA)
    return frame


def draw_incident_boxes(frame, incidents, label, color=RED):
    """Thick highlighted box + tag around each incident bbox."""
    s = _scale(frame)
    th = max(2, int(round(4 * s)))
    fs = 0.65 * s
    for inc in incidents:
        for key in ("bbox", "bbox_other"):
            if key not in inc:
                continue
            x1, y1, x2, y2 = [int(v) for v in inc[key]]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, th)
        x1, y1 = int(inc["bbox"][0]), int(inc["bbox"][1])
        (tw, tth), _ = cv2.getTextSize(label, FONT, fs, 2)
        top = max(0, y1 - tth - 10)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 10, top + tth + 10), color, -1)
        cv2.putText(frame, label, (x1 + 5, top + tth + 3), FONT, fs, WHITE, 2, cv2.LINE_AA)
    return frame


def draw_stats_panel(frame, title, subtitle, sections):
    """
    Draw the table on the left side of the frame.

    sections: list of (header_text, [(label, value_text, value_color), ...])
    """
    s = _scale(frame)
    margin = int(14 * s)
    width = int(340 * s)
    pad = int(14 * s)
    title_h = int(58 * s)
    head_h = int(32 * s)
    row_h = int(36 * s)
    gap = int(10 * s)

    total_h = title_h + sum(head_h + row_h * len(rows) + gap for _, rows in sections)
    x0, y0 = margin, margin
    x1, y1 = x0 + width, min(frame.shape[0] - margin, y0 + total_h)

    # semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), PANEL_BG, -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (90, 90, 100), 1)

    # title
    cv2.putText(frame, title, (x0 + pad, y0 + int(26 * s)), FONT, 0.72 * s, WHITE,
                max(1, int(2 * s)), cv2.LINE_AA)
    cv2.putText(frame, subtitle, (x0 + pad, y0 + int(48 * s)), FONT, 0.46 * s, GRAY,
                1, cv2.LINE_AA)

    y = y0 + title_h
    for header, rows in sections:
        cv2.rectangle(frame, (x0, y), (x1, y + head_h), HEADER_BG, -1)
        cv2.putText(frame, header, (x0 + pad, y + int(22 * s)), FONT, 0.52 * s, WHITE,
                    1, cv2.LINE_AA)
        y += head_h
        for label, value, color in rows:
            cv2.putText(frame, label, (x0 + pad, y + int(25 * s)), FONT, 0.58 * s, WHITE,
                        1, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(value, FONT, 0.8 * s, max(2, int(2 * s)))
            cv2.putText(frame, value, (x1 - pad - tw, y + int(27 * s)), FONT, 0.8 * s,
                        color, max(2, int(2 * s)), cv2.LINE_AA)
            y += row_h
            cv2.line(frame, (x0 + pad, y), (x1 - pad, y), (60, 60, 68), 1)
        y += gap
    return frame
