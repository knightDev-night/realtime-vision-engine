"""Frame annotation — draws boxes, labels, trails and the counting line.

We draw with OpenCV rather than Ultralytics' built-in ``results.plot()`` because
we need control the built-in plotter does not give us: stable per-track colours,
motion trails, the virtual line, and the live counter overlay.

Colour note: OpenCV uses **BGR**, not RGB. Every tuple below is (blue, green, red).
"""

from __future__ import annotations

import cv2
import numpy as np

from app.schemas.detection import Detection, LineConfig, LineCounts
from app.services.tracker import Track

# A perceptually distinct palette. Indexed by class id so a "car" is always the
# same colour, which makes the video far easier to read than random colours.
_PALETTE: tuple[tuple[int, int, int], ...] = (
    (56, 56, 255),    # red
    (151, 157, 255),  # pink
    (31, 112, 255),   # orange
    (29, 178, 255),   # amber
    (49, 210, 207),   # yellow-green
    (10, 249, 72),    # green
    (23, 204, 146),   # teal
    (134, 219, 61),   # spring
    (52, 147, 26),    # forest
    (187, 212, 0),    # cyan
    (168, 153, 44),   # steel
    (255, 194, 0),    # sky
    (147, 69, 52),    # navy
    (255, 115, 100),  # periwinkle
    (236, 24, 0),     # blue
    (255, 56, 132),   # violet
    (133, 0, 82),     # purple
    (255, 56, 203),   # magenta
    (200, 149, 255),  # lavender
    (199, 55, 255),   # orchid
)

_LINE_COLOR = (0, 255, 255)      # yellow
_LINE_GLOW = (40, 40, 40)
_TEXT_COLOR = (255, 255, 255)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def color_for(class_id: int) -> tuple[int, int, int]:
    """Deterministic colour for a class id."""
    return _PALETTE[class_id % len(_PALETTE)]


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    *,
    show_confidence: bool = True,
    show_track_id: bool = True,
    thickness: int | None = None,
) -> np.ndarray:
    """Draw one labelled rectangle per detection. Mutates and returns ``frame``."""
    height, width = frame.shape[:2]
    # Scale line/text with resolution so a 320p and a 1080p frame look alike.
    box_thickness = thickness or max(1, round(0.002 * max(height, width)))
    font_scale = max(0.4, min(0.8, 0.0009 * max(height, width)))
    font_thickness = max(1, box_thickness - 1)

    for detection in detections:
        color = color_for(detection.class_id)
        x1, y1 = int(detection.box.x1), int(detection.box.y1)
        x2, y2 = int(detection.box.x2), int(detection.box.y2)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thickness, lineType=cv2.LINE_AA)

        label = detection.class_name
        if show_track_id and detection.track_id is not None:
            label = f"#{detection.track_id} {label}"
        if show_confidence:
            label = f"{label} {detection.confidence:.0%}"

        _draw_label(frame, label, (x1, y1), color, font_scale, font_thickness, box_thickness)

    return frame


def _draw_label(
    frame: np.ndarray,
    text: str,
    anchor: tuple[int, int],
    color: tuple[int, int, int],
    font_scale: float,
    font_thickness: int,
    box_thickness: int,
) -> None:
    """Filled caption above the box, flipped inside it when near the top edge."""
    x, y = anchor
    (text_w, text_h), baseline = cv2.getTextSize(text, _FONT, font_scale, font_thickness)
    pad = 3

    outside = y - text_h - baseline - pad >= 0
    top = y - text_h - baseline - pad if outside else y
    bottom = y if outside else y + text_h + baseline + pad

    cv2.rectangle(
        frame,
        (x, top),
        (x + text_w + 2 * pad, bottom),
        color,
        thickness=cv2.FILLED,
    )
    cv2.putText(
        frame,
        text,
        (x + pad, bottom - baseline - pad // 2),
        _FONT,
        font_scale,
        _contrast_color(color),
        font_thickness,
        lineType=cv2.LINE_AA,
    )


def _contrast_color(bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    """Black or white text, whichever is readable on the given background.

    Uses the ITU-R BT.601 luma formula — green contributes most to perceived
    brightness, blue least.
    """
    blue, green, red = bgr
    luma = 0.299 * red + 0.587 * green + 0.114 * blue
    return (0, 0, 0) if luma > 140 else (255, 255, 255)


def draw_trails(frame: np.ndarray, tracks: list[Track], max_points: int = 20) -> np.ndarray:
    """Fading polyline behind each object showing where it has been.

    Purely cosmetic, but it makes the line-crossing logic visually obvious:
    you can see the trail cut through the line at the moment the counter ticks.
    """
    for track in tracks:
        points = track.trail[-max_points:]
        if len(points) < 2:
            continue
        color = color_for(track.class_id)
        for index in range(1, len(points)):
            # Older segments get thinner: 1px at the tail, up to 3px at the head.
            weight = index / len(points)
            cv2.line(
                frame,
                (int(points[index - 1][0]), int(points[index - 1][1])),
                (int(points[index][0]), int(points[index][1])),
                color,
                max(1, int(3 * weight)),
                lineType=cv2.LINE_AA,
            )
    return frame


def draw_counting_line(
    frame: np.ndarray,
    config: LineConfig,
    counts: LineCounts | None = None,
) -> np.ndarray:
    """Draw the virtual line, its endpoints, and the running totals."""
    if not config.enabled:
        return frame

    height, width = frame.shape[:2]
    start = (int(config.start.x * width), int(config.start.y * height))
    end = (int(config.end.x * width), int(config.end.y * height))
    thickness = max(2, round(0.0025 * max(height, width)))

    # Dark under-stroke first so the line stays visible on bright backgrounds.
    cv2.line(frame, start, end, _LINE_GLOW, thickness + 3, lineType=cv2.LINE_AA)
    cv2.line(frame, start, end, _LINE_COLOR, thickness, lineType=cv2.LINE_AA)
    for point in (start, end):
        cv2.circle(frame, point, thickness + 3, _LINE_COLOR, -1, lineType=cv2.LINE_AA)

    if counts and counts.total:
        _draw_counts_panel(frame, counts)
    return frame


def _draw_counts_panel(frame: np.ndarray, counts: LineCounts) -> None:
    """Semi-transparent stats panel in the top-left corner."""
    height, width = frame.shape[:2]
    font_scale = max(0.4, min(0.7, 0.0008 * max(height, width)))
    thickness = 1
    line_height = int(22 * font_scale / 0.5)

    rows = [f"LINE TOTAL: {counts.grand_total}"]
    for name in sorted(counts.total, key=lambda k: -counts.total[k]):
        up = counts.up.get(name, 0)
        down = counts.down.get(name, 0)
        rows.append(f"{name}: {counts.total[name]}  (^{up} v{down})")

    panel_w = max(cv2.getTextSize(row, _FONT, font_scale, thickness)[0][0] for row in rows) + 20
    panel_h = line_height * len(rows) + 14

    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 0), cv2.FILLED)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, dst=frame)
    cv2.rectangle(frame, (10, 10), (10 + panel_w, 10 + panel_h), _LINE_COLOR, 1, lineType=cv2.LINE_AA)

    for index, row in enumerate(rows):
        cv2.putText(
            frame,
            row,
            (20, 10 + 20 + index * line_height),
            _FONT,
            font_scale,
            _LINE_COLOR if index == 0 else _TEXT_COLOR,
            thickness,
            lineType=cv2.LINE_AA,
        )


def draw_hud(frame: np.ndarray, fps: float, inference_ms: float, object_count: int) -> np.ndarray:
    """Small performance read-out in the top-right corner."""
    height, width = frame.shape[:2]
    font_scale = max(0.4, min(0.7, 0.0008 * max(height, width)))
    text = f"{fps:.1f} FPS | {inference_ms:.0f} ms | {object_count} obj"
    (text_w, text_h), baseline = cv2.getTextSize(text, _FONT, font_scale, 1)

    x2, y1 = width - 10, 10
    x1, y2 = x2 - text_w - 16, y1 + text_h + baseline + 10

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), cv2.FILLED)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, dst=frame)
    cv2.putText(
        frame,
        text,
        (x1 + 8, y2 - baseline - 3),
        _FONT,
        font_scale,
        (0, 255, 140),
        1,
        lineType=cv2.LINE_AA,
    )
    return frame


def annotate(
    frame: np.ndarray,
    detections: list[Detection],
    tracks: list[Track],
    line: LineConfig,
    counts: LineCounts,
    fps: float,
    inference_ms: float,
    *,
    show_trails: bool = True,
) -> np.ndarray:
    """Full annotation pass, drawn back-to-front."""
    if show_trails:
        draw_trails(frame, tracks)
    draw_detections(frame, detections)
    draw_counting_line(frame, line, counts)
    draw_hud(frame, fps, inference_ms, len(detections))
    return frame
