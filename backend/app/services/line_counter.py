"""Virtual counting line — counts objects crossing a user-drawn line.

THE IDEA
--------
Draw a line across the scene. Every tracked object leaves a trail of centre
points, one per frame. When the short segment between an object's *previous*
centre and its *current* centre intersects the line, that object has crossed --
count it once, note the direction, and never count that same ``track_id`` again.

WHY SEGMENT INTERSECTION AND NOT "WHICH SIDE OF THE LINE AM I ON?"
------------------------------------------------------------------
The naive approach compares which side of the (infinite) line the object sits
on and fires when the sign flips. That produces false counts for objects moving
far off to the side, well beyond the ends of the drawn line, because an infinite
line has no ends. Testing whether the two *segments* properly intersect handles
the endpoints correctly for free.

DIRECTION
---------
The sign of the 2-D cross product ``(B-A) x (P-A)`` tells you which side of the
line ``A->B`` the point ``P`` is on. Going negative -> positive is called
direction "up"; positive -> negative is "down". Those labels are arbitrary but
consistent: flipping the line's start and end swaps them.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone

from app.core.config import settings
from app.schemas.detection import LineConfig, LineCounts, Point
from app.services.tracker import Track

Vec = tuple[float, float]


def _cross(origin: Vec, a: Vec, b: Vec) -> float:
    """2-D cross product of ``(a - origin)`` and ``(b - origin)``.

    Positive => ``b`` is counter-clockwise from ``a`` around ``origin``.
    Zero     => the three points are collinear.
    """
    return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])


def segments_intersect(p1: Vec, p2: Vec, q1: Vec, q2: Vec) -> bool:
    """True if segment ``p1p2`` properly intersects segment ``q1q2``.

    Standard orientation test: the segments cross when each one separates the
    other's endpoints, i.e. the two cross products have opposite signs on both
    sides. Collinear/touching cases are treated as "no crossing" — an object
    that only grazes the line should not be double counted on the next frame.
    """
    d1 = _cross(q1, q2, p1)
    d2 = _cross(q1, q2, p2)
    d3 = _cross(p1, p2, q1)
    d4 = _cross(p1, p2, q2)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


@dataclass(slots=True)
class CrossingEvent:
    """Emitted once, the frame an object crosses the line."""

    track_id: int
    object_name: str
    confidence: float
    direction: str  # "up" | "down"
    timestamp: datetime


@dataclass(slots=True)
class LineCounter:
    """Per-session crossing tallies for one virtual line."""

    config: LineConfig = field(default_factory=LineConfig)
    # Only these classes are counted (COCO names). Defaults to person/car/motorcycle.
    counted_classes: set[str] = field(
        default_factory=lambda: {name.lower() for name in settings.COUNTING_CLASSES}
    )

    up: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    down: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    # Track ids already counted, so one object is never counted twice.
    _counted_ids: set[int] = field(default_factory=set)

    def configure(self, config: LineConfig) -> None:
        """Move the line. Existing tallies are kept; only geometry changes."""
        self.config = config

    def reset(self) -> None:
        self.up.clear()
        self.down.clear()
        self._counted_ids.clear()

    def update(self, tracks: list[Track], width: int, height: int) -> list[CrossingEvent]:
        """Check every track for a crossing this frame.

        Args:
            tracks: confirmed tracks updated in the current frame.
            width / height: frame size in pixels, used to turn the normalised
                line coordinates into pixel coordinates.
        """
        if not self.config.enabled or width <= 0 or height <= 0:
            return []

        line_a = self._to_pixels(self.config.start, width, height)
        line_b = self._to_pixels(self.config.end, width, height)
        if line_a == line_b:  # degenerate line, nothing to cross
            return []

        now = datetime.now(timezone.utc)
        events: list[CrossingEvent] = []

        for track in tracks:
            if track.track_id in self._counted_ids:
                continue
            if track.class_name.lower() not in self.counted_classes:
                continue

            previous = track.previous_center
            if previous is None:  # needs at least two frames of history
                continue
            current = track.center

            if not segments_intersect(previous, current, line_a, line_b):
                continue

            direction = self._direction(previous, current, line_a, line_b)
            bucket = self.up if direction == "up" else self.down
            bucket[track.class_name] += 1
            self._counted_ids.add(track.track_id)

            events.append(
                CrossingEvent(
                    track_id=track.track_id,
                    object_name=track.class_name,
                    confidence=track.confidence,
                    direction=direction,
                    timestamp=now,
                )
            )

        return events

    def snapshot(self) -> LineCounts:
        """Current tallies in the shape the API returns."""
        up = dict(self.up)
        down = dict(self.down)
        total = {
            name: up.get(name, 0) + down.get(name, 0)
            for name in set(up) | set(down)
        }
        return LineCounts(
            up=up,
            down=down,
            total=total,
            grand_total=sum(total.values()),
        )

    # ------------------------------------------------------------- internals #
    @staticmethod
    def _to_pixels(point: Point, width: int, height: int) -> Vec:
        return (point.x * width, point.y * height)

    @staticmethod
    def _direction(previous: Vec, current: Vec, line_a: Vec, line_b: Vec) -> str:
        """Which way the object went, from the sign flip of the cross product."""
        before = _cross(line_a, line_b, previous)
        after = _cross(line_a, line_b, current)
        return "up" if before < 0 <= after else "down"
