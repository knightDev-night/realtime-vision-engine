"""Virtual counting line tests.

The counter is the feature most likely to silently produce wrong numbers, so
these cover the failure modes that matter: double counting, counting objects
that pass beyond the ends of the line, and direction confusion.
"""

from __future__ import annotations

from app.schemas.detection import BoundingBox, LineConfig, Point
from app.services.line_counter import LineCounter, segments_intersect
from app.services.tracker import Track

WIDTH, HEIGHT = 640, 480

# A horizontal line across the middle of the frame.
MIDLINE = LineConfig(start=Point(x=0.0, y=0.5), end=Point(x=1.0, y=0.5), enabled=True)


def make_track(
    track_id: int = 1,
    class_name: str = "car",
    class_id: int = 2,
    trail: list[tuple[float, float]] | None = None,
) -> Track:
    """A track whose trail ends at its current centre."""
    trail = trail or [(320.0, 100.0), (320.0, 300.0)]
    cx, cy = trail[-1]
    return Track(
        track_id=track_id,
        class_id=class_id,
        class_name=class_name,
        box=BoundingBox(x1=cx - 20, y1=cy - 20, x2=cx + 20, y2=cy + 20),
        confidence=0.9,
        hits=5,
        trail=list(trail),
    )


class TestSegmentIntersection:
    def test_crossing_segments(self) -> None:
        assert segments_intersect((0, 0), (10, 10), (0, 10), (10, 0))

    def test_parallel_segments(self) -> None:
        assert not segments_intersect((0, 0), (10, 0), (0, 5), (10, 5))

    def test_segments_that_would_cross_if_extended(self) -> None:
        """The classic bug: an infinite line would say yes, a segment says no."""
        assert not segments_intersect((0, 0), (1, 1), (5, 10), (10, 5))

    def test_touching_endpoint_is_not_a_crossing(self) -> None:
        assert not segments_intersect((0, 0), (5, 5), (5, 5), (10, 0))


class TestLineCounter:
    def test_counts_object_crossing_downward(self) -> None:
        counter = LineCounter(config=MIDLINE)
        # y goes 100 -> 300, crossing y=240 (0.5 * 480).
        events = counter.update([make_track(trail=[(320, 100), (320, 300)])], WIDTH, HEIGHT)

        assert len(events) == 1
        assert events[0].object_name == "car"
        snapshot = counter.snapshot()
        assert snapshot.total["car"] == 1
        assert snapshot.grand_total == 1

    def test_object_is_counted_only_once(self) -> None:
        """Sitting on the line for many frames must still be a single count."""
        counter = LineCounter(config=MIDLINE)
        track = make_track(track_id=7, trail=[(320, 100), (320, 300)])
        counter.update([track], WIDTH, HEIGHT)

        for y in (305, 310, 315):
            track.trail.append((320.0, float(y)))
            counter.update([track], WIDTH, HEIGHT)

        assert counter.snapshot().grand_total == 1

    def test_opposite_directions_are_separated(self) -> None:
        counter = LineCounter(config=MIDLINE)
        counter.update([make_track(track_id=1, trail=[(320, 100), (320, 300)])], WIDTH, HEIGHT)
        counter.update([make_track(track_id=2, trail=[(320, 300), (320, 100)])], WIDTH, HEIGHT)

        snapshot = counter.snapshot()
        assert sum(snapshot.up.values()) == 1
        assert sum(snapshot.down.values()) == 1
        assert snapshot.total["car"] == 2

    def test_object_beyond_the_line_ends_is_not_counted(self) -> None:
        """A short line must not count traffic passing outside it."""
        short_line = LineConfig(
            start=Point(x=0.0, y=0.5), end=Point(x=0.25, y=0.5), enabled=True
        )
        counter = LineCounter(config=short_line)
        # x = 600 px is far to the right of the line's end at 160 px.
        events = counter.update([make_track(trail=[(600, 100), (600, 300)])], WIDTH, HEIGHT)

        assert events == []
        assert counter.snapshot().grand_total == 0

    def test_object_moving_parallel_is_not_counted(self) -> None:
        counter = LineCounter(config=MIDLINE)
        events = counter.update([make_track(trail=[(100, 100), (500, 100)])], WIDTH, HEIGHT)
        assert events == []

    def test_only_configured_classes_are_counted(self) -> None:
        counter = LineCounter(config=MIDLINE, counted_classes={"person", "car", "motorcycle"})
        crossing = [
            make_track(track_id=1, class_name="car", class_id=2, trail=[(320, 100), (320, 300)]),
            make_track(track_id=2, class_name="person", class_id=0, trail=[(200, 100), (200, 300)]),
            make_track(track_id=3, class_name="motorcycle", class_id=3, trail=[(400, 100), (400, 300)]),
            make_track(track_id=4, class_name="dog", class_id=16, trail=[(500, 100), (500, 300)]),
        ]
        counter.update(crossing, WIDTH, HEIGHT)

        totals = counter.snapshot().total
        assert totals == {"car": 1, "person": 1, "motorcycle": 1}
        assert "dog" not in totals

    def test_new_track_without_history_is_not_counted(self) -> None:
        """One point is not a path; a crossing needs two frames."""
        counter = LineCounter(config=MIDLINE)
        events = counter.update([make_track(trail=[(320, 300)])], WIDTH, HEIGHT)
        assert events == []

    def test_disabled_line_counts_nothing(self) -> None:
        counter = LineCounter(config=MIDLINE.model_copy(update={"enabled": False}))
        assert counter.update([make_track(trail=[(320, 100), (320, 300)])], WIDTH, HEIGHT) == []

    def test_degenerate_line_is_ignored(self) -> None:
        zero_length = LineConfig(start=Point(x=0.5, y=0.5), end=Point(x=0.5, y=0.5))
        counter = LineCounter(config=zero_length)
        assert counter.update([make_track(trail=[(320, 100), (320, 300)])], WIDTH, HEIGHT) == []

    def test_vertical_line_counts_horizontal_traffic(self) -> None:
        vertical = LineConfig(start=Point(x=0.5, y=0.0), end=Point(x=0.5, y=1.0), enabled=True)
        counter = LineCounter(config=vertical)
        events = counter.update([make_track(trail=[(100, 240), (500, 240)])], WIDTH, HEIGHT)
        assert len(events) == 1

    def test_reset_clears_counts_and_allows_recount(self) -> None:
        counter = LineCounter(config=MIDLINE)
        track = make_track(track_id=1, trail=[(320, 100), (320, 300)])
        counter.update([track], WIDTH, HEIGHT)
        assert counter.snapshot().grand_total == 1

        counter.reset()
        assert counter.snapshot().grand_total == 0

        counter.update([make_track(track_id=1, trail=[(320, 100), (320, 300)])], WIDTH, HEIGHT)
        assert counter.snapshot().grand_total == 1

    def test_snapshot_totals_add_up(self) -> None:
        counter = LineCounter(config=MIDLINE)
        counter.update([make_track(track_id=1, trail=[(320, 100), (320, 300)])], WIDTH, HEIGHT)
        counter.update([make_track(track_id=2, trail=[(300, 300), (300, 100)])], WIDTH, HEIGHT)

        snapshot = counter.snapshot()
        assert snapshot.grand_total == sum(snapshot.total.values())
        assert snapshot.grand_total == sum(snapshot.up.values()) + sum(snapshot.down.values())
