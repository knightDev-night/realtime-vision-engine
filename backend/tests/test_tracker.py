"""Tracker tests — identity is the foundation everything else stands on."""

from __future__ import annotations

import pytest

from app.schemas.detection import BoundingBox
from app.services.tracker import CentroidTracker, iou
from tests.conftest import make_detection


class TestIoU:
    def test_identical_boxes_score_one(self) -> None:
        box = BoundingBox(x1=0, y1=0, x2=10, y2=10)
        assert iou(box, box) == pytest.approx(1.0)

    def test_disjoint_boxes_score_zero(self) -> None:
        a = BoundingBox(x1=0, y1=0, x2=10, y2=10)
        b = BoundingBox(x1=100, y1=100, x2=110, y2=110)
        assert iou(a, b) == 0.0

    def test_half_overlap(self) -> None:
        a = BoundingBox(x1=0, y1=0, x2=10, y2=10)   # area 100
        b = BoundingBox(x1=5, y1=0, x2=15, y2=10)   # area 100, 50 shared
        assert iou(a, b) == pytest.approx(50 / 150)

    def test_touching_edges_score_zero(self) -> None:
        a = BoundingBox(x1=0, y1=0, x2=10, y2=10)
        b = BoundingBox(x1=10, y1=0, x2=20, y2=10)
        assert iou(a, b) == 0.0


class TestTracking:
    def test_new_detection_creates_track(self) -> None:
        tracker = CentroidTracker(min_hits=1)
        detections = [make_detection()]
        tracks = tracker.update(detections)

        assert len(tracks) == 1
        assert detections[0].track_id is not None
        assert detections[0].track_id == tracks[0].track_id

    def test_id_is_stable_across_frames(self) -> None:
        """The same object drifting slowly must keep one id."""
        tracker = CentroidTracker(min_hits=1)
        first = [make_detection(x1=10, y1=10, x2=50, y2=90)]
        tracker.update(first)
        original_id = first[0].track_id

        for step in range(1, 6):
            moved = [make_detection(x1=10 + step * 4, y1=10, x2=50 + step * 4, y2=90)]
            tracker.update(moved)
            assert moved[0].track_id == original_id

    def test_teleporting_object_gets_new_id(self) -> None:
        tracker = CentroidTracker(min_hits=1)
        first = [make_detection(x1=10, y1=10, x2=50, y2=90)]
        tracker.update(first)

        far = [make_detection(x1=500, y1=300, x2=560, y2=400)]
        tracker.update(far)
        assert far[0].track_id != first[0].track_id

    def test_identity_never_crosses_classes(self) -> None:
        """A car appearing exactly where a person was must not inherit its id."""
        tracker = CentroidTracker(min_hits=1)
        person = [make_detection(class_id=0, class_name="person")]
        tracker.update(person)

        car = [make_detection(class_id=2, class_name="car")]
        tracker.update(car)
        assert car[0].track_id != person[0].track_id

    def test_track_survives_brief_occlusion(self) -> None:
        tracker = CentroidTracker(min_hits=1, max_age=5)
        detections = [make_detection()]
        tracker.update(detections)
        original_id = detections[0].track_id

        for _ in range(3):  # object hidden for 3 frames
            tracker.update([])
        assert len(tracker.tracks) == 1

        reappeared = [make_detection()]
        tracker.update(reappeared)
        assert reappeared[0].track_id == original_id

    def test_track_expires_after_max_age(self) -> None:
        tracker = CentroidTracker(min_hits=1, max_age=3)
        tracker.update([make_detection()])
        for _ in range(5):
            tracker.update([])
        assert tracker.tracks == []

    def test_min_hits_suppresses_one_frame_false_positives(self) -> None:
        """A blip seen in a single frame must not be reported as confirmed."""
        tracker = CentroidTracker(min_hits=3)
        assert tracker.update([make_detection()]) == []
        assert tracker.update([make_detection()]) == []
        assert len(tracker.update([make_detection()])) == 1

    def test_velocity_prediction_helps_fast_objects(self) -> None:
        """A fast mover is matched because the track is projected forward."""
        tracker = CentroidTracker(min_hits=1, iou_threshold=0.25)
        positions = [0, 30, 60, 90]
        ids = []
        for x in positions:
            detections = [make_detection(x1=x, y1=10, x2=x + 40, y2=90)]
            tracker.update(detections)
            ids.append(detections[0].track_id)
        assert len(set(ids)) == 1, f"expected one identity, got {ids}"

    def test_two_objects_keep_separate_ids(self) -> None:
        tracker = CentroidTracker(min_hits=1)
        detections = [
            make_detection(x1=10, y1=10, x2=50, y2=90),
            make_detection(x1=300, y1=10, x2=340, y2=90),
        ]
        tracker.update(detections)
        assert detections[0].track_id != detections[1].track_id

    def test_trail_records_history(self) -> None:
        tracker = CentroidTracker(min_hits=1)
        for step in range(4):
            tracker.update([make_detection(x1=10 + step * 5, x2=50 + step * 5)])
        assert len(tracker.tracks[0].trail) == 4
        assert tracker.tracks[0].previous_center is not None

    def test_reset_clears_everything(self) -> None:
        tracker = CentroidTracker(min_hits=1)
        tracker.update([make_detection()])
        tracker.reset()
        assert tracker.tracks == []
        assert tracker.active_count == 0
