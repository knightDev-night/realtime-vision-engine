"""A lightweight multi-object tracker (IoU + centroid association).

WHY A TRACKER IS NEEDED AT ALL
------------------------------
YOLO is *stateless*: it looks at one frame and reports boxes. It has no idea
that the car in frame 51 is the same car it saw in frame 50. But "count the cars
that cross this line" is impossible without that knowledge -- otherwise you would
count the same car once per frame while it sits on the line.

A tracker adds identity: it assigns each object a ``track_id`` that stays
constant across frames, so we can watch a single object's path and fire exactly
one count when that path crosses the line.

HOW THIS ONE WORKS (SORT, minus the Kalman filter)
--------------------------------------------------
For every new frame:

1. **Predict** -- shift each existing track's box by its recent velocity, so a
   fast-moving object is compared against where it *should* be now, not where it
   was last frame.
2. **Match** -- score every (track, detection) pair with IoU. Greedily accept
   the highest-scoring pairs above a threshold, one detection per track.
   Matching is done *per class*: a person can never inherit a car's id.
3. **Update** -- matched tracks absorb the new box and refresh their velocity.
4. **Age** -- unmatched tracks are kept alive for ``max_age`` frames (they may
   just be briefly occluded), then deleted.
5. **Create** -- unmatched detections become new tentative tracks. A track is
   only reported once it has been seen ``min_hits`` times, which suppresses the
   one-frame false positives YOLO occasionally produces.

This is deliberately simple and dependency-free: it has no global state, so each
webcam session owns its own instance and sessions can never interfere. For
crowded scenes with heavy occlusion, swap in Ultralytics' ByteTrack/BoT-SORT --
see docs/YOLO_EXPLAINED.md for how.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count
from typing import ClassVar

from app.core.config import settings
from app.schemas.detection import BoundingBox, Detection

_id_counter = count(1)


def iou(a: BoundingBox, b: BoundingBox) -> float:
    """Intersection over Union of two boxes: overlap area / combined area.

    1.0 means identical, 0.0 means no overlap at all. It is the standard way to
    ask "are these two boxes describing the same thing?".
    """
    inter_x1 = max(a.x1, b.x1)
    inter_y1 = max(a.y1, b.y1)
    inter_x2 = min(a.x2, b.x2)
    inter_y2 = min(a.y2, b.y2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    if intersection <= 0.0:
        return 0.0

    union = max(a.width, 0.0) * max(a.height, 0.0) + max(b.width, 0.0) * max(b.height, 0.0) - intersection
    return intersection / union if union > 0.0 else 0.0


def normalised_center_distance(a: BoundingBox, b: BoundingBox) -> float:
    """Distance between two box centres, in units of their average diagonal.

    Scale-invariant by construction: 0.5 means "half a box-length apart",
    whether the boxes are 20 px or 400 px wide.
    """
    ax, ay = a.center
    bx, by = b.center
    distance = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5

    diag_a = (a.width**2 + a.height**2) ** 0.5
    diag_b = (b.width**2 + b.height**2) ** 0.5
    scale = 0.5 * (diag_a + diag_b)
    return distance / scale if scale > 0.0 else float("inf")


@dataclass(slots=True)
class Track:
    """One tracked object's state."""

    track_id: int
    class_id: int
    class_name: str
    box: BoundingBox
    confidence: float

    hits: int = 1                 # total detections matched to this track
    age: int = 0                  # frames since creation
    time_since_update: int = 0    # frames since last match (0 = seen this frame)
    velocity: tuple[float, float] = (0.0, 0.0)  # centre movement per frame, px
    trail: list[tuple[float, float]] = field(default_factory=list)  # centre history

    # Set from the owning tracker's configuration, so a tracker constructed with
    # custom settings actually behaves that way (rather than silently reading
    # the global default).
    min_hits: int = 2

    # ClassVar, not a field: shared by every track and kept out of __init__.
    MAX_TRAIL: ClassVar[int] = 32

    @property
    def center(self) -> tuple[float, float]:
        return self.box.center

    @property
    def previous_center(self) -> tuple[float, float] | None:
        """Centre in the previous frame — the other end of the motion segment."""
        return self.trail[-2] if len(self.trail) >= 2 else None

    @property
    def is_confirmed(self) -> bool:
        return self.hits >= self.min_hits

    def predicted_box(self) -> BoundingBox:
        """Where this object is expected to be now, given its velocity."""
        dx, dy = self.velocity
        return BoundingBox(
            x1=self.box.x1 + dx,
            y1=self.box.y1 + dy,
            x2=self.box.x2 + dx,
            y2=self.box.y2 + dy,
        )

    def update(self, detection: Detection) -> None:
        old_cx, old_cy = self.box.center
        new_cx, new_cy = detection.box.center

        # Exponential smoothing on velocity: responsive but not jittery.
        alpha = 0.6
        self.velocity = (
            alpha * (new_cx - old_cx) + (1 - alpha) * self.velocity[0],
            alpha * (new_cy - old_cy) + (1 - alpha) * self.velocity[1],
        )

        self.box = detection.box
        self.confidence = detection.confidence
        self.hits += 1
        self.time_since_update = 0
        self._push_trail((new_cx, new_cy))

    def mark_missed(self) -> None:
        """No detection matched this frame — coast along the last known velocity."""
        self.time_since_update += 1
        dx, dy = self.velocity
        self.box = BoundingBox(
            x1=self.box.x1 + dx,
            y1=self.box.y1 + dy,
            x2=self.box.x2 + dx,
            y2=self.box.y2 + dy,
        )
        self._push_trail(self.box.center)

    def _push_trail(self, point: tuple[float, float]) -> None:
        self.trail.append(point)
        if len(self.trail) > self.MAX_TRAIL:
            del self.trail[0]


class CentroidTracker:
    """Per-session multi-object tracker. Not thread-safe by design.

    Each webcam session owns exactly one instance and frames for a session are
    processed one at a time, so no locking is needed.
    """

    def __init__(
        self,
        iou_threshold: float | None = None,
        max_age: int | None = None,
        min_hits: int | None = None,
        max_center_distance: float | None = None,
    ) -> None:
        self.iou_threshold = iou_threshold if iou_threshold is not None else settings.TRACK_IOU_THRESHOLD
        self.max_age = max_age if max_age is not None else settings.TRACK_MAX_AGE
        self.min_hits = min_hits if min_hits is not None else settings.TRACK_MIN_HITS
        self.max_center_distance = (
            max_center_distance
            if max_center_distance is not None
            else settings.TRACK_MAX_CENTER_DISTANCE
        )
        self.tracks: list[Track] = []

    def reset(self) -> None:
        self.tracks.clear()

    @property
    def active_count(self) -> int:
        return sum(1 for t in self.tracks if t.is_confirmed and t.time_since_update == 0)

    def update(self, detections: list[Detection]) -> list[Track]:
        """Advance the tracker by one frame.

        Returns the tracks that were matched in *this* frame and are confirmed.
        The input ``Detection`` objects are mutated in place to carry their
        assigned ``track_id``, so callers can render ids straight from them.
        """
        for track in self.tracks:
            track.age += 1

        matches, unmatched_detections, unmatched_tracks = self._associate(detections)

        for track_index, detection_index in matches:
            detection = detections[detection_index]
            self.tracks[track_index].update(detection)
            detection.track_id = self.tracks[track_index].track_id

        for track_index in unmatched_tracks:
            self.tracks[track_index].mark_missed()

        for detection_index in unmatched_detections:
            detection = detections[detection_index]
            track = Track(
                track_id=next(_id_counter),
                class_id=detection.class_id,
                class_name=detection.class_name,
                box=detection.box,
                confidence=detection.confidence,
                trail=[detection.box.center],
                min_hits=self.min_hits,
            )
            self.tracks.append(track)
            detection.track_id = track.track_id

        # Retire tracks that have been missing too long.
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        return [t for t in self.tracks if t.time_since_update == 0 and t.is_confirmed]

    def _associate(
        self, detections: list[Detection]
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Greedy matching between predicted tracks and new detections.

        A full Hungarian assignment would be marginally more optimal, but greedy
        matching is what SORT does and it is O(n log n) with no scipy
        dependency. With at most ~100 boxes per frame the difference is noise.
        """
        if not self.tracks:
            return [], list(range(len(detections))), []
        if not detections:
            return [], [], list(range(len(self.tracks)))

        predicted = [track.predicted_box() for track in self.tracks]

        candidates: list[tuple[float, int, int]] = []
        for t_idx, track in enumerate(self.tracks):
            for d_idx, detection in enumerate(detections):
                # Class-consistent matching: identity never jumps between classes.
                if track.class_id != detection.class_id:
                    continue
                score = self._score(predicted[t_idx], detection.box)
                if score > 0.0:
                    candidates.append((score, t_idx, d_idx))

        candidates.sort(key=lambda item: item[0], reverse=True)

        matches: list[tuple[int, int]] = []
        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        for _score, t_idx, d_idx in candidates:
            if t_idx in used_tracks or d_idx in used_detections:
                continue
            matches.append((t_idx, d_idx))
            used_tracks.add(t_idx)
            used_detections.add(d_idx)

        unmatched_detections = [i for i in range(len(detections)) if i not in used_detections]
        unmatched_tracks = [i for i in range(len(self.tracks)) if i not in used_tracks]
        return matches, unmatched_detections, unmatched_tracks

    def _score(self, predicted: BoundingBox, detected: BoundingBox) -> float:
        """Association affinity in ``[0, 1]``; 0 means "cannot be the same object".

        IoU alone breaks down for fast movers. A car crossing the frame at 30 px
        per frame in a 40 px box barely overlaps its own previous position, so a
        pure-IoU tracker hands it a new id every frame — and a counter built on
        those ids reports one car as five.

        So: prefer IoU when the boxes overlap, and fall back to *how far the
        centre moved, relative to the object's own size* when they do not. The
        fallback is deliberately capped below ``iou_threshold`` so that any real
        overlap always outranks any proximity guess during greedy matching.
        """
        overlap = iou(predicted, detected)
        if overlap >= self.iou_threshold:
            return overlap

        distance = normalised_center_distance(predicted, detected)
        if distance >= self.max_center_distance:
            return 0.0

        proximity = 1.0 - (distance / self.max_center_distance)
        return min(proximity * self.iou_threshold, self.iou_threshold * 0.99)
