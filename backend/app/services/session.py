"""Per-client session state.

A "session" is one webcam stream. It owns everything that must persist between
frames but must NOT be shared between clients:

  * the tracker (track ids are meaningful only within one stream)
  * the line counter (its tallies belong to that stream)
  * the FPS meter
  * the client's current settings (confidence, line position, ...)

The YOLO model itself is deliberately *not* here — it is stateless and shared.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from app.core.config import settings
from app.core.logging import get_logger
from app.schemas.detection import LineConfig, SessionInfo
from app.services.fps import FPSMeter
from app.services.line_counter import LineCounter
from app.services.tracker import CentroidTracker

logger = get_logger(__name__)


@dataclass(slots=True)
class Session:
    """Mutable state for one client stream."""

    session_id: str
    tracker: CentroidTracker = field(default_factory=CentroidTracker)
    line_counter: LineCounter = field(default_factory=LineCounter)
    fps_meter: FPSMeter = field(default_factory=FPSMeter)

    confidence: float = field(default_factory=lambda: settings.CONFIDENCE_THRESHOLD)
    iou: float = field(default_factory=lambda: settings.IOU_THRESHOLD)
    return_image: bool = True

    frame_id: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_seen: float = field(default_factory=time.monotonic)

    # Serialises frames within one session: a client that fires frames faster
    # than we can process them must not have two frames racing through the same
    # tracker, which would corrupt track ids.
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def touch(self) -> None:
        self.last_seen = time.monotonic()

    def next_frame_id(self) -> int:
        self.frame_id += 1
        return self.frame_id

    def configure(
        self,
        *,
        line: LineConfig | None = None,
        confidence: float | None = None,
        iou: float | None = None,
        return_image: bool | None = None,
    ) -> None:
        if line is not None:
            self.line_counter.configure(line)
        if confidence is not None:
            self.confidence = confidence
        if iou is not None:
            self.iou = iou
        if return_image is not None:
            self.return_image = return_image

    def reset(self) -> None:
        """Clear tracking + counting state, keep the configured line."""
        self.tracker.reset()
        self.line_counter.reset()
        self.fps_meter.reset()
        self.frame_id = 0

    def info(self) -> SessionInfo:
        return SessionInfo(
            session_id=self.session_id,
            frames_processed=self.fps_meter.frames_processed,
            fps=self.fps_meter.fps,
            line=self.line_counter.config,
            line_counts=self.line_counter.snapshot(),
            active_tracks=self.tracker.active_count,
            created_at=self.created_at,
            last_seen_at=datetime.now(timezone.utc),
        )


class SessionManager:
    """Registry of live sessions with TTL-based cleanup.

    Without eviction a long-running server would accumulate a tracker and a
    counter for every browser tab that ever connected — a slow memory leak.
    """

    def __init__(self, ttl_seconds: float | None = None, max_sessions: int | None = None) -> None:
        self._sessions: dict[str, Session] = {}
        self._lock = asyncio.Lock()
        self._ttl = ttl_seconds if ttl_seconds is not None else settings.SESSION_TTL_SECONDS
        self._max = max_sessions if max_sessions is not None else settings.MAX_SESSIONS
        self._sweeper: asyncio.Task[None] | None = None

    async def get_or_create(self, session_id: str) -> Session:
        async with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                self._evict_if_full()
                session = Session(session_id=session_id)
                self._sessions[session_id] = session
                logger.info("Session %s created (%d active)", session_id, len(self._sessions))
            session.touch()
            return session

    async def get(self, session_id: str) -> Session | None:
        async with self._lock:
            return self._sessions.get(session_id)

    async def drop(self, session_id: str) -> bool:
        async with self._lock:
            removed = self._sessions.pop(session_id, None) is not None
        if removed:
            logger.info("Session %s dropped", session_id)
        return removed

    async def all(self) -> list[Session]:
        async with self._lock:
            return list(self._sessions.values())

    def _evict_if_full(self) -> None:
        """Make room by discarding the least recently used session."""
        while len(self._sessions) >= self._max:
            oldest_id = min(self._sessions, key=lambda sid: self._sessions[sid].last_seen)
            self._sessions.pop(oldest_id, None)
            logger.warning("Session limit reached; evicted least-recent session %s", oldest_id)

    async def sweep(self) -> int:
        """Remove sessions idle for longer than the TTL. Returns how many went."""
        cutoff = time.monotonic() - self._ttl
        async with self._lock:
            stale = [sid for sid, s in self._sessions.items() if s.last_seen < cutoff]
            for session_id in stale:
                self._sessions.pop(session_id, None)
        if stale:
            logger.info("Swept %d idle session(s): %s", len(stale), ", ".join(stale))
        return len(stale)

    async def start_sweeper(self) -> None:
        if self._sweeper is not None:
            return

        async def _loop() -> None:
            while True:
                try:
                    await asyncio.sleep(settings.SESSION_SWEEP_INTERVAL_SECONDS)
                    await self.sweep()
                except asyncio.CancelledError:
                    raise
                except Exception:  # pragma: no cover - keep the loop alive
                    logger.exception("Session sweeper iteration failed")

        self._sweeper = asyncio.create_task(_loop(), name="session-sweeper")
        logger.info("Session sweeper started (ttl=%.0fs)", self._ttl)

    async def stop_sweeper(self) -> None:
        if self._sweeper is None:
            return
        self._sweeper.cancel()
        try:
            await self._sweeper
        except asyncio.CancelledError:
            pass
        self._sweeper = None
