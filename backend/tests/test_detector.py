"""Integration tests against the real YOLO weights.

Skipped automatically when the checkpoint is not present, so a fresh clone can
run ``pytest`` without a 6 MB download. To include them:

    python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
    pytest -m slow
"""

from __future__ import annotations

import numpy as np
import pytest

from app.core.config import settings
from app.services.detector import ModelNotLoadedError, YOLODetector

pytestmark = pytest.mark.slow

_WEIGHTS_AVAILABLE = settings.model_path.exists()
requires_weights = pytest.mark.skipif(
    not _WEIGHTS_AVAILABLE,
    reason=f"weights not found at {settings.model_path}; run with -m slow after downloading",
)


@pytest.fixture(scope="module")
def detector() -> YOLODetector:
    instance = YOLODetector()
    instance.load()
    instance.warmup()
    yield instance
    instance.unload()


class TestModelLoading:
    def test_predict_before_load_raises(self) -> None:
        fresh = YOLODetector()
        with pytest.raises(ModelNotLoadedError):
            fresh.predict(np.zeros((64, 64, 3), dtype=np.uint8))

    @requires_weights
    def test_coco_class_list(self, detector: YOLODetector) -> None:
        """The pretrained checkpoint knows the 80 COCO classes."""
        names = detector.class_names
        assert len(names) == 80
        assert names[0] == "person"
        assert names[2] == "car"
        assert names[3] == "motorcycle"

    @requires_weights
    def test_class_ids_for_counting_classes(self, detector: YOLODetector) -> None:
        ids = detector.class_ids_for(["person", "car", "motorcycle"])
        assert sorted(ids) == [0, 2, 3]

    @requires_weights
    def test_unknown_class_names_are_ignored(self, detector: YOLODetector) -> None:
        assert detector.class_ids_for(["unicorn"]) == []


@requires_weights
class TestInference:
    def test_blank_frame_yields_no_detections(self, detector: YOLODetector) -> None:
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        assert detector.predict(blank, confidence=0.5).detections == []

    def test_timings_are_reported(self, detector: YOLODetector) -> None:
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = detector.predict(frame)
        assert result.inference_ms > 0.0
        assert result.total_ms >= result.inference_ms

    def test_results_are_sorted_by_confidence(self, detector: YOLODetector) -> None:
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        confidences = [d.confidence for d in detector.predict(frame, confidence=0.05).detections]
        assert confidences == sorted(confidences, reverse=True)

    def test_boxes_stay_inside_the_frame(self, detector: YOLODetector) -> None:
        """Coordinates must be rescaled back from the letterboxed input."""
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        for detection in detector.predict(frame, confidence=0.05).detections:
            assert -1 <= detection.box.x1 <= 641
            assert -1 <= detection.box.y1 <= 481
            assert detection.box.x2 >= detection.box.x1
            assert detection.box.y2 >= detection.box.y1

    def test_higher_confidence_never_yields_more_boxes(self, detector: YOLODetector) -> None:
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        loose = len(detector.predict(frame, confidence=0.05).detections)
        strict = len(detector.predict(frame, confidence=0.80).detections)
        assert strict <= loose

    def test_class_filter_restricts_output(self, detector: YOLODetector) -> None:
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = detector.predict(frame, confidence=0.05, classes=[0])
        assert all(d.class_id == 0 for d in result.detections)

    def test_max_detections_is_enforced(self, detector: YOLODetector) -> None:
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        result = detector.predict(frame, confidence=0.01, max_detections=3)
        assert len(result.detections) <= 3

    def test_empty_frame_raises(self, detector: YOLODetector) -> None:
        with pytest.raises(ValueError):
            detector.predict(np.array([], dtype=np.uint8))

    def test_non_square_and_tiny_frames_are_handled(self, detector: YOLODetector) -> None:
        """Letterboxing must cope with any aspect ratio."""
        for shape in ((100, 400, 3), (400, 100, 3), (32, 32, 3)):
            detector.predict(np.random.randint(0, 255, shape, dtype=np.uint8))
