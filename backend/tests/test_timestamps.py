"""Timestamps must reach the browser with an explicit UTC offset.

SQLite has no native datetime type, so SQLAlchemy returns **naive** values even
for ``DateTime(timezone=True)`` columns. If those are serialised as-is, the JSON
carries no ``Z``/offset — and JavaScript's ``new Date()`` parses a bare ISO
string as *local* time. Every detection then appears shifted by the viewer's UTC
offset: a one-minute-old row rendering as an hour old.

The bug is silent (no error, just wrong times) and invisible to anyone testing
in UTC, so it gets its own tests.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app.schemas.detection import (
    ClassSummary,
    DetectionRecord,
    SessionInfo,
    StatsSummary,
    TimeBucket,
    _ensure_utc,
)


class TestEnsureUtc:
    def test_naive_is_assumed_utc(self) -> None:
        naive = datetime(2026, 8, 5, 9, 4, 21)
        result = _ensure_utc(naive)
        assert result.tzinfo is timezone.utc
        assert result.hour == 9  # the clock reading is unchanged, only tagged

    def test_aware_is_converted_not_relabelled(self) -> None:
        """A +02:00 value must shift to 07:04 UTC, not be relabelled 09:04 UTC."""
        aware = datetime(2026, 8, 5, 9, 4, 21, tzinfo=timezone(timedelta(hours=2)))
        result = _ensure_utc(aware)
        assert result.tzinfo is timezone.utc
        assert result.hour == 7

    def test_already_utc_is_unchanged(self) -> None:
        value = datetime(2026, 8, 5, 9, 4, 21, tzinfo=timezone.utc)
        assert _ensure_utc(value) == value


class TestSerialisation:
    """The serialised string must carry an offset a browser will honour."""

    @staticmethod
    def _naive_record() -> DetectionRecord:
        return DetectionRecord(
            id=1,
            timestamp=datetime(2026, 8, 5, 9, 4, 21, 254222),  # naive, as SQLite returns
            object_name="person",
            confidence=0.87,
            session_id="s",
            track_id=3,
        )

    def test_detection_record_is_offset_aware(self) -> None:
        assert self._naive_record().timestamp.tzinfo is not None

    def test_json_carries_an_explicit_offset(self) -> None:
        payload = self._naive_record().model_dump(mode="json")
        assert payload["timestamp"].endswith(("Z", "+00:00")), payload["timestamp"]

    def test_class_summary_bounds_are_offset_aware(self) -> None:
        summary = ClassSummary(
            object_name="car",
            total=5,
            avg_confidence=0.8,
            max_confidence=0.9,
            first_seen=datetime(2026, 8, 5, 9, 0, 0),
            last_seen=datetime(2026, 8, 5, 9, 5, 0),
        )
        assert summary.first_seen.tzinfo is not None
        assert summary.last_seen.tzinfo is not None

    def test_time_bucket_is_offset_aware(self) -> None:
        bucket = TimeBucket(bucket=datetime(2026, 8, 5, 9, 0, 0), count=3)
        assert bucket.model_dump(mode="json")["bucket"].endswith(("Z", "+00:00"))

    def test_stats_summary_since_is_offset_aware(self) -> None:
        summary = StatsSummary(
            total_detections=0,
            unique_classes=0,
            by_class=[],
            since=datetime(2026, 8, 5, 9, 0, 0),
        )
        assert summary.since is not None and summary.since.tzinfo is not None

    def test_session_info_timestamps_are_offset_aware(self) -> None:
        from app.schemas.detection import LineConfig, LineCounts

        info = SessionInfo(
            session_id="s",
            frames_processed=1,
            fps=10.0,
            line=LineConfig(),
            line_counts=LineCounts(),
            active_tracks=0,
            created_at=datetime(2026, 8, 5, 9, 0, 0),
            last_seen_at=datetime(2026, 8, 5, 9, 1, 0),
        )
        assert info.created_at.tzinfo is not None
        assert info.last_seen_at.tzinfo is not None


class TestEndToEnd:
    def test_api_timestamps_round_trip_correctly(self, client, jpeg_bytes) -> None:
        """A row written now must read back as ~now, not offset by hours."""
        from tests.test_api import wait_for

        client.post(
            "/api/detect",
            files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
            data={"session_id": "tz"},
        )

        def fetch():
            body = client.get("/api/stats/detections?session_id=tz").json()
            return body if body["total"] >= 1 else None

        body = wait_for(fetch)
        assert body is not None

        raw = body["items"][0]["timestamp"]
        assert raw.endswith(("Z", "+00:00")), f"no UTC marker in {raw!r}"

        # Parsed back, the row must be seconds old — not an offset's worth of hours.
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        age = abs((datetime.now(timezone.utc) - parsed).total_seconds())
        assert age < 60, f"timestamp is {age:.0f}s off — timezone handling is wrong"

    def test_detection_response_timestamp_is_offset_aware(self, client, jpeg_bytes) -> None:
        response = client.post(
            "/api/detect",
            files={"file": ("f.jpg", jpeg_bytes, "image/jpeg")},
            data={"session_id": "tz2"},
        )
        assert response.json()["timestamp"].endswith(("Z", "+00:00"))
