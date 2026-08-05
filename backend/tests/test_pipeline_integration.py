"""End-to-end pipeline test: detection -> tracking -> counting -> persistence.

The unit tests cover each stage in isolation. This one drives a scripted object
across the counting line through the *real* pipeline and asserts that a single
crossing is counted and written to the database — the behaviour a user actually
cares about, and the one that breaks if any two stages stop agreeing.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np
import pytest

from app.schemas.detection import BoundingBox, Detection
from tests.conftest import StubDetector

FRAME_WIDTH, FRAME_HEIGHT = 640, 480

# A horizontal line across the middle of the frame => y = 240 px.
MIDLINE = {
    "start": {"x": 0.0, "y": 0.5},
    "end": {"x": 1.0, "y": 0.5},
    "enabled": True,
}


def car_at(y_center: float) -> Detection:
    """A car-sized box centred on the frame, at a given height."""
    return Detection(
        class_id=2,
        class_name="car",
        confidence=0.92,
        box=BoundingBox(x1=280.0, y1=y_center - 40, x2=360.0, y2=y_center + 40),
    )


class ScriptedDetector(StubDetector):
    """Returns one detection per call, walking down a scripted path."""

    def __init__(self, path: list[float]) -> None:
        super().__init__()
        self.path = path
        self.index = 0

    def predict(self, frame, **kwargs):  # type: ignore[no-untyped-def]
        y = self.path[min(self.index, len(self.path) - 1)]
        self.index += 1
        self._detections = [car_at(y)]
        return super().predict(frame, **kwargs)


@pytest.fixture
def crossing_client(tmp_path, monkeypatch):
    """A TestClient whose detector walks a car from y=100 down to y=380."""
    from fastapi.testclient import TestClient

    import app.core.config as config_module
    import app.db.database as database_module
    import app.main as main_module
    from app.services.writer import writer as writer_singleton

    db_url = f"sqlite+aiosqlite:///{(tmp_path / 'crossing.db').as_posix()}"
    monkeypatch.setattr(config_module.settings, "DATABASE_URL", db_url, raising=False)
    monkeypatch.setattr(database_module.settings, "DATABASE_URL", db_url, raising=False)
    monkeypatch.setattr(config_module.settings, "WARMUP_ON_STARTUP", False, raising=False)
    monkeypatch.setattr(writer_singleton, "interval", 0.05, raising=False)

    database_module._engine = None
    database_module._session_factory = None

    # Steps of 40 px: comfortably matched by the tracker, and crossing y=240.
    detector = ScriptedDetector([100, 140, 180, 220, 260, 300, 340, 380])
    monkeypatch.setattr(main_module, "YOLODetector", lambda *a, **k: detector)

    from app.main import create_app

    with TestClient(create_app()) as client:
        yield client, detector

    database_module._engine = None
    database_module._session_factory = None


def frame_payload() -> str:
    blank = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 127, dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", blank)
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode()


class TestCrossingPipeline:
    def test_object_crossing_the_line_is_counted_exactly_once(self, crossing_client) -> None:
        client, detector = crossing_client
        payload = frame_payload()

        with client.websocket_connect("/ws/detect?session_id=cross") as ws:
            assert ws.receive_json()["type"] == "ready"

            results = []
            for _ in range(len(detector.path)):
                ws.send_json({
                    "type": "frame",
                    "image": payload,
                    "confidence": 0.2,
                    "return_image": False,
                    "line": MIDLINE,
                })
                message = ws.receive_json()
                assert message["type"] == "result"
                results.append(message)

        final = results[-1]["line_counts"]

        # One car, one crossing — not one per frame spent past the line.
        assert final["grand_total"] == 1, f"expected a single crossing, got {final}"
        assert final["total"]["car"] == 1
        # Moving down the frame is a single consistent direction.
        assert sum(final["up"].values()) + sum(final["down"].values()) == 1

    def test_track_id_is_stable_across_the_whole_path(self, crossing_client) -> None:
        """If identity broke mid-path, the crossing count would be wrong."""
        client, detector = crossing_client
        payload = frame_payload()

        track_ids = set()
        with client.websocket_connect("/ws/detect?session_id=stable") as ws:
            ws.receive_json()
            for _ in range(len(detector.path)):
                ws.send_json({"type": "frame", "image": payload, "return_image": False,
                              "line": MIDLINE})
                for detection in ws.receive_json()["detections"]:
                    if detection["track_id"] is not None:
                        track_ids.add(detection["track_id"])

        assert len(track_ids) == 1, f"identity changed mid-path: {track_ids}"

    def test_crossing_is_persisted_to_the_database(self, crossing_client) -> None:
        client, detector = crossing_client
        payload = frame_payload()

        with client.websocket_connect("/ws/detect?session_id=persist") as ws:
            ws.receive_json()
            for _ in range(len(detector.path)):
                ws.send_json({"type": "frame", "image": payload, "return_image": False,
                              "line": MIDLINE})
                ws.receive_json()

        from tests.test_api import wait_for

        crossings = wait_for(
            lambda: client.get("/api/stats/crossings?session_id=persist").json() or None
        )
        assert crossings, "crossing was never written to the database"
        assert sum(crossings["car"].values()) == 1

    def test_detections_carry_confidence_and_timestamp(self, crossing_client) -> None:
        """The three columns the project requires must all be populated."""
        client, _ = crossing_client
        payload = frame_payload()

        with client.websocket_connect("/ws/detect?session_id=rows") as ws:
            ws.receive_json()
            for _ in range(3):
                ws.send_json({"type": "frame", "image": payload, "return_image": False})
                ws.receive_json()

        from tests.test_api import wait_for

        def fetch():
            body = client.get("/api/stats/detections?session_id=rows").json()
            return body if body["total"] >= 3 else None

        body = wait_for(fetch)
        assert body is not None

        row = body["items"][0]
        assert row["object_name"] == "car"
        assert row["confidence"] == pytest.approx(0.92)
        assert row["timestamp"]
        assert row["track_id"] is not None

    def test_reset_clears_counts_mid_stream(self, crossing_client) -> None:
        client, detector = crossing_client
        payload = frame_payload()

        with client.websocket_connect("/ws/detect?session_id=reset") as ws:
            ws.receive_json()
            for _ in range(len(detector.path)):
                ws.send_json({"type": "frame", "image": payload, "return_image": False,
                              "line": MIDLINE})
                last = ws.receive_json()

            assert last["line_counts"]["grand_total"] == 1

            ws.send_json({"type": "reset"})
            config = ws.receive_json()
            assert config["type"] == "config"
            assert config["line_counts"]["grand_total"] == 0

    def test_line_can_be_disabled_and_stops_counting(self, crossing_client) -> None:
        client, detector = crossing_client
        payload = frame_payload()
        disabled = {**MIDLINE, "enabled": False}

        with client.websocket_connect("/ws/detect?session_id=off") as ws:
            ws.receive_json()
            for _ in range(len(detector.path)):
                ws.send_json({"type": "frame", "image": payload, "return_image": False,
                              "line": disabled})
                last = ws.receive_json()

        assert last["line_counts"]["grand_total"] == 0
