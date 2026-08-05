"""Background database writer.

WHY NOT JUST ``await session.add(...)`` IN THE REQUEST?
------------------------------------------------------
At 25 FPS with 8 objects per frame that is 200 INSERTs per second. Committing
each one inside the request would dominate the frame budget and drag FPS down,
and SQLite would be fsync-ing constantly.

Instead the detection path only does ``queue.put_nowait(row)`` — effectively
free — and a single background task drains the queue, batching rows and
committing them every ``DB_WRITE_INTERVAL_SECONDS`` or every
``DB_WRITE_BATCH_SIZE`` rows, whichever comes first.

The queue is **bounded**. If the database somehow cannot keep up, we drop the
newest rows and log it, rather than growing the queue until the process runs out
of memory. Losing analytics rows is acceptable; falling over is not.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

from app.core.config import settings
from app.core.logging import get_logger
from app.db.database import get_session_factory
from app.db.repository import bulk_insert_crossings, bulk_insert_detections

logger = get_logger(__name__)


class DetectionWriter:
    """Buffers detection and crossing rows, flushes them in batches."""

    def __init__(
        self,
        batch_size: int | None = None,
        interval: float | None = None,
        max_queue: int | None = None,
    ) -> None:
        self.batch_size = batch_size or settings.DB_WRITE_BATCH_SIZE
        self.interval = interval or settings.DB_WRITE_INTERVAL_SECONDS
        self._queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(
            maxsize=max_queue or settings.DB_QUEUE_MAX_SIZE
        )
        self._task: asyncio.Task[None] | None = None
        self._running = False

        self.rows_written = 0
        self.rows_dropped = 0

    # ------------------------------------------------------------- lifecycle #
    async def start(self) -> None:
        if self._task is not None:
            return
        self._running = True
        self._task = asyncio.create_task(self._run(), name="detection-writer")
        logger.info(
            "Detection writer started (batch=%d, interval=%.1fs)", self.batch_size, self.interval
        )

    async def stop(self) -> None:
        """Stop accepting rows, flush whatever is queued, then exit."""
        if self._task is None:
            return
        self._running = False
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._task = None
        await self._drain_and_flush()
        logger.info(
            "Detection writer stopped (written=%d, dropped=%d)", self.rows_written, self.rows_dropped
        )

    # ---------------------------------------------------------------- enqueue #
    def enqueue_detection(self, row: dict[str, Any]) -> None:
        self._put("detection", row)

    def enqueue_crossing(self, row: dict[str, Any]) -> None:
        self._put("crossing", row)

    def _put(self, kind: str, row: dict[str, Any]) -> None:
        try:
            self._queue.put_nowait((kind, row))
        except asyncio.QueueFull:
            self.rows_dropped += 1
            # Log at most once per 1000 drops to avoid flooding the log.
            if self.rows_dropped % 1000 == 1:
                logger.warning(
                    "Detection write queue full; dropped %d row(s) so far", self.rows_dropped
                )

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    # ------------------------------------------------------------------- loop #
    async def _run(self) -> None:
        while self._running:
            try:
                await asyncio.sleep(self.interval)
                await self._drain_and_flush()
            except asyncio.CancelledError:
                raise
            except Exception:  # pragma: no cover - never kill the writer
                logger.exception("Writer flush failed; continuing")

    async def _drain_and_flush(self) -> None:
        detections: list[dict[str, Any]] = []
        crossings: list[dict[str, Any]] = []

        # Pull everything currently queued, capped so one flush stays bounded.
        limit = max(self.batch_size, 1) * 20
        while len(detections) + len(crossings) < limit:
            try:
                kind, row = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            (detections if kind == "detection" else crossings).append(row)

        if not detections and not crossings:
            return

        try:
            factory = get_session_factory()
            async with factory() as session:
                written = await bulk_insert_detections(session, detections)
                written += await bulk_insert_crossings(session, crossings)
            self.rows_written += written
            logger.debug("Flushed %d row(s) to SQLite", written)
        except Exception:
            logger.exception(
                "Failed to flush %d detection(s) and %d crossing(s)", len(detections), len(crossings)
            )


# Single instance shared by the app; wired into app.state at startup.
writer = DetectionWriter()
