"""Tests for the smaller services: FPS meter, image codecs, annotator, sessions."""

from __future__ import annotations

import asyncio
import base64

import numpy as np
import pytest

from app.schemas.detection import LineConfig, LineCounts, Point
from app.services import annotator
from app.services.detector import decode_image, encode_jpeg, resolve_device
from app.services.fps import FPSMeter
from app.services.pipeline import strip_data_uri
from app.services.session import SessionManager
from tests.conftest import make_detection


class FakeClock:
    """Deterministic time source, so FPS tests never sleep."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class TestFPSMeter:
    def test_first_frame_has_no_rate(self) -> None:
        """One timestamp is not an interval; FPS is undefined until the second."""
        assert FPSMeter().tick() == 0.0

    def test_steady_rate_is_measured(self) -> None:
        clock = FakeClock()
        meter = FPSMeter(window=10, clock=clock)
        for _ in range(11):
            meter.tick()
            clock.now += 0.05  # 20 FPS
        assert meter.fps == pytest.approx(20.0, rel=0.05)

    def test_averages_over_the_window_not_the_last_frame(self) -> None:
        """One slow frame must not crash the reading to near zero."""
        clock = FakeClock()
        meter = FPSMeter(window=10, clock=clock)
        for _ in range(10):
            meter.tick()
            clock.now += 0.05
        clock.now += 0.30  # one 300 ms hiccup
        meter.tick()
        assert meter.fps > 10.0

    def test_reports_zero_when_the_stream_goes_quiet(self) -> None:
        clock = FakeClock()
        meter = FPSMeter(window=10, stale_after=2.0, clock=clock)
        for _ in range(5):
            meter.tick()
            clock.now += 0.05
        assert meter.fps > 0.0

        clock.now += 5.0  # client stopped sending
        assert meter.fps == 0.0

    def test_counts_frames(self) -> None:
        meter = FPSMeter()
        for _ in range(7):
            meter.tick()
        assert meter.frames_processed == 7

    def test_average_inference_time(self) -> None:
        meter = FPSMeter()
        for value in (10.0, 20.0, 30.0):
            meter.tick(inference_ms=value)
        assert meter.avg_inference_ms == pytest.approx(20.0)

    def test_reset(self) -> None:
        meter = FPSMeter()
        meter.tick()
        meter.reset()
        assert meter.frames_processed == 0 and meter.fps == 0.0


class TestImageCodecs:
    def test_roundtrip(self) -> None:
        original = np.full((120, 160, 3), 90, dtype=np.uint8)
        decoded = decode_image(encode_jpeg(original))
        assert decoded.shape == original.shape

    def test_empty_payload_raises(self) -> None:
        with pytest.raises(ValueError, match="Empty"):
            decode_image(b"")

    def test_garbage_payload_raises(self) -> None:
        with pytest.raises(ValueError, match="decode"):
            decode_image(b"\x00\x01\x02 definitely not an image")

    def test_jpeg_quality_affects_size(self) -> None:
        frame = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        assert len(encode_jpeg(frame, quality=95)) > len(encode_jpeg(frame, quality=20))


class TestDataUri:
    def test_strips_prefix(self) -> None:
        payload = base64.b64encode(b"hello").decode()
        assert strip_data_uri(f"data:image/jpeg;base64,{payload}") == b"hello"

    def test_accepts_bare_base64(self) -> None:
        assert strip_data_uri(base64.b64encode(b"hello").decode()) == b"hello"

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError):
            strip_data_uri("")


class TestAnnotator:
    def test_draws_without_error_and_changes_pixels(self) -> None:
        frame = np.full((480, 640, 3), 127, dtype=np.uint8)
        before = frame.copy()
        annotator.draw_detections(frame, [make_detection(x1=50, y1=50, x2=200, y2=300)])
        assert not np.array_equal(frame, before)

    def test_handles_empty_detections(self) -> None:
        frame = np.full((100, 100, 3), 127, dtype=np.uint8)
        assert annotator.draw_detections(frame, []).shape == (100, 100, 3)

    def test_box_at_frame_edge_does_not_crash(self) -> None:
        """A label anchored at y=0 has no room above it and must flip inside."""
        frame = np.full((480, 640, 3), 127, dtype=np.uint8)
        annotator.draw_detections(frame, [make_detection(x1=0, y1=0, x2=100, y2=100)])

    def test_counting_line_is_drawn(self) -> None:
        frame = np.full((480, 640, 3), 127, dtype=np.uint8)
        before = frame.copy()
        annotator.draw_counting_line(
            frame,
            LineConfig(start=Point(x=0.0, y=0.5), end=Point(x=1.0, y=0.5)),
            LineCounts(up={"car": 2}, down={"car": 1}, total={"car": 3}, grand_total=3),
        )
        assert not np.array_equal(frame, before)

    def test_disabled_line_draws_nothing(self) -> None:
        frame = np.full((480, 640, 3), 127, dtype=np.uint8)
        before = frame.copy()
        annotator.draw_counting_line(frame, LineConfig(enabled=False), None)
        assert np.array_equal(frame, before)

    def test_colours_are_stable_per_class(self) -> None:
        assert annotator.color_for(2) == annotator.color_for(2)
        assert annotator.color_for(0) != annotator.color_for(1)

    def test_label_text_contrasts_with_background(self) -> None:
        assert annotator._contrast_color((255, 255, 255)) == (0, 0, 0)
        assert annotator._contrast_color((10, 10, 10)) == (255, 255, 255)

    def test_hud_renders(self) -> None:
        frame = np.full((480, 640, 3), 127, dtype=np.uint8)
        before = frame.copy()
        annotator.draw_hud(frame, 24.5, 41.0, 3)
        assert not np.array_equal(frame, before)


class TestDeviceResolution:
    def test_explicit_device_is_respected(self) -> None:
        assert resolve_device("cpu") == "cpu"
        assert resolve_device("cuda:1") == "cuda:1"

    def test_auto_returns_something_usable(self) -> None:
        assert resolve_device("auto") in {"cpu", "mps"} or resolve_device("auto").startswith("cuda")


class TestSessionManager:
    def test_get_or_create_is_idempotent(self) -> None:
        async def run() -> None:
            manager = SessionManager()
            first = await manager.get_or_create("x")
            second = await manager.get_or_create("x")
            assert first is second

        asyncio.run(run())

    def test_sessions_are_independent(self) -> None:
        async def run() -> None:
            manager = SessionManager()
            a = await manager.get_or_create("a")
            b = await manager.get_or_create("b")
            a.next_frame_id()
            assert a.frame_id == 1 and b.frame_id == 0

        asyncio.run(run())

    def test_drop_removes_session(self) -> None:
        async def run() -> None:
            manager = SessionManager()
            await manager.get_or_create("gone")
            assert await manager.drop("gone") is True
            assert await manager.get("gone") is None

        asyncio.run(run())

    def test_idle_sessions_are_swept(self) -> None:
        """A session idle for longer than the TTL is evicted.

        The session's clock is rewound rather than slept through: Windows'
        ``time.monotonic()`` has ~15.6 ms granularity, so a short real sleep
        may not advance it at all and the test would fail intermittently.
        """

        async def run() -> None:
            manager = SessionManager(ttl_seconds=60.0)
            session = await manager.get_or_create("stale")
            session.last_seen -= 120.0  # pretend it has been idle two minutes

            assert await manager.sweep() == 1
            assert await manager.all() == []

        asyncio.run(run())

    def test_recently_used_sessions_survive_the_sweep(self) -> None:
        async def run() -> None:
            manager = SessionManager(ttl_seconds=60.0)
            await manager.get_or_create("fresh")

            assert await manager.sweep() == 0
            assert len(await manager.all()) == 1

        asyncio.run(run())

    def test_least_recent_session_is_evicted_at_capacity(self) -> None:
        async def run() -> None:
            manager = SessionManager(max_sessions=2)
            await manager.get_or_create("first")
            await asyncio.sleep(0.01)
            await manager.get_or_create("second")
            await asyncio.sleep(0.01)
            await manager.get_or_create("third")

            ids = {s.session_id for s in await manager.all()}
            assert "first" not in ids
            assert len(ids) == 2

        asyncio.run(run())

    def test_reset_preserves_configured_line(self) -> None:
        async def run() -> None:
            manager = SessionManager()
            session = await manager.get_or_create("cfg")
            line = LineConfig(start=Point(x=0.1, y=0.2), end=Point(x=0.9, y=0.8))
            session.configure(line=line, confidence=0.7)
            session.reset()

            assert session.line_counter.config.start.x == 0.1
            assert session.confidence == 0.7
            assert session.frame_id == 0

        asyncio.run(run())
