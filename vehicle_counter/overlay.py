"""Drawing: bounding boxes plus the on-screen count panel."""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from .detector import Detection

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
DIM = (185, 185, 185)
INK = (20, 20, 20)

def _bgr(hex_colour: str) -> tuple[int, int, int]:
    value = hex_colour.lstrip("#")
    r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


# BGR. Fixed categorical order from a palette validated for colour-blind
# safety (car, truck, bus pass every pairwise check); the web pages use the
# same slots, so a car is the same blue in the video and on the page.
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "car": _bgr("#3987e5"),
    "truck": _bgr("#d95926"),
    "bus": _bgr("#199e70"),
    "motorcycle": _bgr("#c98500"),
    "bicycle": _bgr("#d55181"),
    "train": _bgr("#0ca30c"),
}
DEFAULT_COLOR = _bgr("#898781")
# Label text inside a coloured box: white, except near-black on yellow.
DARK_INK_LABELS = {"motorcycle"}

Rect = tuple[int, int, int, int]  # x, y, w, h

PANEL_X = 10
PANEL_Y = 10
PANEL_W = 208
LINE_H = 20


def color_for(label: str) -> tuple[int, int, int]:
    return CLASS_COLORS.get(label.lower(), DEFAULT_COLOR)


def _overlaps(a: Rect, b: Rect) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def panel_rect(
    counts: Counter[str],
    cumulative: Counter[str] | None = None,
    show_fps: bool = True,
) -> Rect:
    """Geometry of the count panel, shared by the drawing and dodging code."""
    rows = max(1, len(counts))
    height = 46 + rows * LINE_H
    if cumulative is not None:
        height += LINE_H + 8
    if show_fps:
        height += LINE_H
    return (PANEL_X, PANEL_Y, PANEL_W, height)


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    show_conf: bool = True,
    show_ids: bool = True,
    avoid: Rect | None = None,
) -> np.ndarray:
    """Draw boxes and labels. Labels shift around `avoid` (the count panel) so the
    vehicle type stays readable even when a box sits under the panel."""
    h_frame, w_frame = frame.shape[:2]
    pad = 3
    scale, thickness = 0.45, 1

    for det in detections:
        color = color_for(det.label)
        cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 2)

        parts = [det.label]
        if show_ids and det.track_id is not None:
            parts.append(f"#{det.track_id}")
        if show_conf:
            parts.append(f"{det.conf:.0%}")
        label = " ".join(parts)

        (tw, th), baseline = cv2.getTextSize(label, FONT, scale, thickness)
        box_w = tw + 2 * pad
        box_h = th + 2 * pad + baseline // 2

        lx = max(0, min(det.x1, w_frame - box_w))
        candidates = [
            det.y1 - box_h,   # above the box (preferred)
            det.y1,           # just inside the top edge
            det.y2,           # below the box
            det.y2 - box_h,   # just inside the bottom edge
        ]
        ly = None
        for cand in candidates:
            if cand < 0 or cand + box_h > h_frame:
                continue
            if avoid is not None and _overlaps((lx, cand, box_w, box_h), avoid):
                continue
            ly = cand
            break
        if ly is None:
            ly = max(0, min(det.y1, h_frame - box_h))

        ink = INK if det.label.lower() in DARK_INK_LABELS else WHITE
        cv2.rectangle(frame, (lx, ly), (lx + box_w, ly + box_h), color, -1)
        cv2.putText(frame, label, (lx + pad, ly + th + pad),
                    FONT, scale, ink, thickness, cv2.LINE_AA)
    return frame


def _shade(frame: np.ndarray, rect: Rect, alpha: float = 0.62) -> None:
    x, y, w, h = rect
    h_frame, w_frame = frame.shape[:2]
    x2, y2 = min(w_frame, x + w), min(h_frame, y + h)
    x, y = max(0, x), max(0, y)
    if x2 <= x or y2 <= y:
        return
    roi = frame[y:y2, x:x2]
    cv2.addWeighted(np.zeros_like(roi), alpha, roi, 1 - alpha, 0, roi)


def draw_counts(
    frame: np.ndarray,
    counts: Counter[str],
    cumulative: Counter[str] | None = None,
    cam_fps: float | None = None,
    det_fps: float | None = None,
) -> np.ndarray:
    """Top-left panel: live per-type counts, the live total, and total seen."""
    show_fps = cam_fps is not None or det_fps is not None
    rect = panel_rect(counts, cumulative, show_fps)
    x, y, width, _ = rect
    _shade(frame, rect)

    cur_y = y + 26
    cv2.putText(frame, f"VEHICLES NOW: {sum(counts.values())}", (x + 12, cur_y),
                FONT, 0.56, WHITE, 2, cv2.LINE_AA)

    cur_y += 8
    rows = counts.most_common()
    if rows:
        for label, n in rows:
            cur_y += LINE_H
            color = color_for(label)
            cv2.circle(frame, (x + 18, cur_y - 4), 4, color, -1)
            cv2.putText(frame, label, (x + 30, cur_y), FONT, 0.48, WHITE, 1, cv2.LINE_AA)
            # the number is text, so it stays in ink; the dot carries the class
            cv2.putText(frame, str(n), (x + width - 34, cur_y),
                        FONT, 0.48, WHITE, 2, cv2.LINE_AA)
    else:
        cur_y += LINE_H
        cv2.putText(frame, "none detected", (x + 30, cur_y),
                    FONT, 0.45, DIM, 1, cv2.LINE_AA)

    if cumulative is not None:
        cur_y += 12
        cv2.line(frame, (x + 12, cur_y), (x + width - 12, cur_y), (90, 90, 90), 1)
        cur_y += LINE_H
        cv2.putText(frame, f"TOTAL SEEN: {sum(cumulative.values())}", (x + 12, cur_y),
                    FONT, 0.48, (120, 240, 255), 1, cv2.LINE_AA)

    if show_fps:
        cur_y += LINE_H
        stats = []
        if cam_fps is not None:
            stats.append(f"CAM {cam_fps:.0f}")
        if det_fps is not None:
            stats.append(f"DET {det_fps:.1f}")
        cv2.putText(frame, " | ".join(stats) + " FPS", (x + 12, cur_y),
                    FONT, 0.42, DIM, 1, cv2.LINE_AA)

    return frame


def annotate(
    frame: np.ndarray,
    detections: list[Detection],
    counts: Counter[str],
    cumulative: Counter[str] | None = None,
    cam_fps: float | None = None,
    det_fps: float | None = None,
    show_conf: bool = True,
) -> np.ndarray:
    out = frame.copy()
    reserved = panel_rect(counts, cumulative,
                          cam_fps is not None or det_fps is not None)
    draw_detections(out, detections, show_conf=show_conf, avoid=reserved)
    draw_counts(out, counts, cumulative, cam_fps, det_fps)
    return out
