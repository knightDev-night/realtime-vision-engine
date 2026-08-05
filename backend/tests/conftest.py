"""Shared pytest fixtures.

The API tests deliberately avoid loading real YOLO weights: a stub detector
makes the suite run in under a second and keeps CI free of a 6 MB download.
The genuine model is exercised separately by ``test_detector.py``, which is
skipped unless the weights are already present.
"""

from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np
import pytest

from app.schemas.detection import BoundingBox, Detection
from app.services.detector import InferenceResult


# --------------------------------------------------------------------------- #
# Image helpers
# --------------------------------------------------------------------------- #
@pytest.fixture
def blank_frame() -> np.ndarray:
    """A 640x480 BGR frame."""
    return np.full((480, 640, 3), 127, dtype=np.uint8)


@pytest.fixture
def jpeg_bytes(blank_frame: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".jpg", blank_frame)
    assert ok
    return buffer.tobytes()


def make_detection(
    class_id: int = 0,
    class_name: str = "person",
    confidence: float = 0.9,
    x1: float = 10.0,
    y1: float = 10.0,
    x2: float = 50.0,
    y2: float = 90.0,
) -> Detection:
    return Detection(
        class_id=class_id,
        class_name=class_name,
        confidence=confidence,
        box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
    )


# --------------------------------------------------------------------------- #
# Stub detector
# --------------------------------------------------------------------------- #
class StubDetector:
    """Drop-in replacement for YOLODetector that returns scripted detections."""

    def __init__(self, detections: list[Detection] | None = None) -> None:
        self.model_name = "stub.pt"
        self.device = "cpu"
        self.image_size = 640
        self.task = "detect"
        self.is_loaded = True
        self.is_warmed_up = True
        self.class_names = {0: "person", 2: "car", 3: "motorcycle"}
        self.calls = 0
        self._detections = detections if detections is not None else [make_detection()]

    def load(self) -> None:
        self.is_loaded = True

    def warmup(self) -> None:
        self.is_warmed_up = True

    def predict(self, frame: np.ndarray, **_kwargs: object) -> InferenceResult:
        self.calls += 1
        return InferenceResult(
            # Fresh copies: the pipeline mutates detections to attach track ids.
            detections=[d.model_copy(deep=True) for d in self._detections],
            preprocess_ms=1.0,
            inference_ms=10.0,
            postprocess_ms=1.0,
            frame_shape=(frame.shape[0], frame.shape[1]),
        )

    def class_ids_for(self, names: list[str]) -> list[int]:
        wanted = {n.lower() for n in names}
        return [i for i, n in self.class_names.items() if n in wanted]

    def unload(self) -> None:
        self.is_loaded = False


@pytest.fixture
def stub_detector() -> StubDetector:
    return StubDetector()


# --------------------------------------------------------------------------- #
# App / client
# --------------------------------------------------------------------------- #
@pytest.fixture
def client(tmp_path, monkeypatch, stub_detector) -> Iterator:
    """A TestClient wired to a temp SQLite file and the stub detector."""
    from fastapi.testclient import TestClient

    import app.core.config as config_module
    import app.db.database as database_module

    db_url = f"sqlite+aiosqlite:///{(tmp_path / 'test.db').as_posix()}"
    monkeypatch.setattr(config_module.settings, "DATABASE_URL", db_url, raising=False)
    monkeypatch.setattr(database_module.settings, "DATABASE_URL", db_url, raising=False)
    monkeypatch.setattr(config_module.settings, "WARMUP_ON_STARTUP", False, raising=False)

    # The writer singleton reads its interval in __init__, at import time — well
    # before this fixture runs — so patch the instance, not the setting.
    from app.services.writer import writer as writer_singleton

    monkeypatch.setattr(writer_singleton, "interval", 0.05, raising=False)

    # Reset the module-level engine so the temp URL is picked up.
    database_module._engine = None
    database_module._session_factory = None

    from app.main import create_app
    from app.services import detector as detector_module

    monkeypatch.setattr(detector_module, "YOLODetector", lambda *a, **k: stub_detector)

    import app.main as main_module

    monkeypatch.setattr(main_module, "YOLODetector", lambda *a, **k: stub_detector)

    app = create_app()
    with TestClient(app) as test_client:
        yield test_client

    database_module._engine = None
    database_module._session_factory = None
