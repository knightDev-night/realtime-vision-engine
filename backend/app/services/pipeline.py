"""The end-to-end frame pipeline.

One frame in, one :class:`DetectionResponse` out:

    bytes -> decode -> DETECT -> TRACK -> COUNT -> ANNOTATE -> encode -> respond
                          |                 |
                          +-------- persist (queued, async) ------+

Both transports (REST ``POST /api/detect`` and ``WS /ws/detect``) call
:meth:`FramePipeline.process`, so the two can never drift apart.

CONCURRENCY MODEL
-----------------
``detector.predict`` is CPU-bound and blocking. Running it directly in the event
loop would freeze every other client. It therefore runs in a small thread pool
(PyTorch releases the GIL during the forward pass, so this gives real
parallelism), while a semaphore caps how many frames may be in flight — an
overloaded server should shed latency, not accumulate an unbounded backlog.
"""

from __future__ import annotations

import asyncio
import base64
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np

from app.core.config import settings
from app.core.logging import get_logger
from app.schemas.detection import (
    ClassCount,
    DetectionRequestOptions,
    DetectionResponse,
    PerformanceStats,
)
from app.services import annotator
from app.services.detector import YOLODetector, decode_image, encode_jpeg
from app.services.session import Session
from app.services.writer import DetectionWriter

logger = get_logger(__name__)

_DATA_URI_PREFIX = "base64,"


def strip_data_uri(payload: str) -> bytes:
    """Decode ``data:image/jpeg;base64,AAA...`` or a bare base64 string."""
    if not payload:
        raise ValueError("Empty image payload")
    marker = payload.find(_DATA_URI_PREFIX)
    encoded = payload[marker + len(_DATA_URI_PREFIX):] if marker != -1 else payload
    try:
        return base64.b64decode(encoded, validate=False)
    except Exception as exc:
        raise ValueError(f"Invalid base64 image payload: {exc}") from exc


class FramePipeline:
    """Orchestrates detection for every incoming frame."""

    def __init__(self, detector: YOLODetector, writer: DetectionWriter) -> None:
        self.detector = detector
        self.writer = writer
        workers = max(1, settings.INFERENCE_WORKERS)
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="yolo")
        # One permit per worker plus a small queue, so a burst is absorbed but a
        # sustained overload starts rejecting instead of queueing forever.
        self._semaphore = asyncio.Semaphore(workers + 2)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    # --------------------------------------------------------------- public #
    async def process(
        self,
        frame_bytes: bytes,
        session: Session,
        options: DetectionRequestOptions,
    ) -> DetectionResponse:
        """Run the full pipeline for one frame."""
        if len(frame_bytes) > settings.MAX_FRAME_BYTES:
            raise ValueError(
                f"Frame too large: {len(frame_bytes)} bytes (limit {settings.MAX_FRAME_BYTES})"
            )

        started = time.perf_counter()
        session.touch()
        session.configure(
            line=options.line,
            confidence=options.confidence,
            iou=options.iou,
            return_image=options.return_image,
        )

        # The session lock serialises frames *within* one stream. Different
        # sessions still run concurrently.
        async with session.lock:
            async with self._semaphore:
                frame = await asyncio.to_thread(decode_image, frame_bytes)
                result = await asyncio.get_running_loop().run_in_executor(
                    self._executor,
                    lambda: self.detector.predict(
                        frame,
                        confidence=session.confidence,
                        iou=session.iou,
                        classes=options.classes,
                    ),
                )

            height, width = frame.shape[:2]
            detections = result.detections

            # --- TRACK: give every detection a stable identity across frames.
            tracks = session.tracker.update(detections)

            # --- COUNT: fire once per object per line crossing.
            events = session.line_counter.update(tracks, width, height)
            line_counts = session.line_counter.snapshot()

            fps = session.fps_meter.tick(result.inference_ms)
            frame_id = session.next_frame_id()

            # --- ANNOTATE (optional: the client may render boxes itself).
            annotate_started = time.perf_counter()
            annotated_image: str | None = None
            if session.return_image:
                annotated = annotator.annotate(
                    frame,
                    detections,
                    tracks,
                    session.line_counter.config,
                    line_counts,
                    fps,
                    result.inference_ms,
                )
                annotated_image = self._to_data_uri(annotated)
            annotate_ms = (time.perf_counter() - annotate_started) * 1000.0

        # --- PERSIST: queued, never awaited on the hot path.
        timestamp = datetime.now(timezone.utc)
        self._persist(session.session_id, detections, events, timestamp)

        total_ms = (time.perf_counter() - started) * 1000.0
        return DetectionResponse(
            session_id=session.session_id,
            frame_id=frame_id,
            timestamp=timestamp,
            width=width,
            height=height,
            detections=detections,
            counts=self._class_counts(detections),
            line_counts=line_counts,
            performance=PerformanceStats(
                fps=fps,
                inference_ms=round(result.inference_ms, 2),
                preprocess_ms=round(result.preprocess_ms, 2),
                postprocess_ms=round(result.postprocess_ms, 2),
                annotate_ms=round(annotate_ms, 2),
                total_ms=round(total_ms, 2),
                frames_processed=session.fps_meter.frames_processed,
            ),
            annotated_image=annotated_image,
        )

    # -------------------------------------------------------------- helpers #
    @staticmethod
    def _to_data_uri(frame: np.ndarray) -> str:
        jpeg = encode_jpeg(frame)
        return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")

    @staticmethod
    def _class_counts(detections: list) -> list[ClassCount]:
        """How many of each class are visible in this frame."""
        tally: dict[str, int] = {}
        for detection in detections:
            tally[detection.class_name] = tally.get(detection.class_name, 0) + 1
        return [
            ClassCount(class_name=name, count=count)
            for name, count in sorted(tally.items(), key=lambda item: (-item[1], item[0]))
        ]

    def _persist(
        self,
        session_id: str,
        detections: list,
        events: list,
        timestamp: datetime,
    ) -> None:
        """Queue rows for the background writer."""
        for detection in detections:
            if detection.confidence < settings.DB_MIN_CONFIDENCE:
                continue
            self.writer.enqueue_detection(
                {
                    "timestamp": timestamp,
                    "object_name": detection.class_name,
                    "confidence": detection.confidence,
                    "session_id": session_id,
                    "track_id": detection.track_id,
                    "class_id": detection.class_id,
                    "x1": detection.box.x1,
                    "y1": detection.box.y1,
                    "x2": detection.box.x2,
                    "y2": detection.box.y2,
                }
            )

        for event in events:
            self.writer.enqueue_crossing(
                {
                    "timestamp": event.timestamp,
                    "object_name": event.object_name,
                    "confidence": event.confidence,
                    "direction": event.direction,
                    "session_id": session_id,
                    "track_id": event.track_id,
                }
            )
