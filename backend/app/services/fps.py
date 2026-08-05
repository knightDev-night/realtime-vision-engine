"""Frames-per-second measurement.

FPS is deceptively easy to get wrong. ``1 / time_for_last_frame`` is what most
tutorials do, and it produces a number that flickers wildly between 12 and 40
several times a second, which is useless on a dashboard.

This meter instead keeps a sliding window of recent frame timestamps and reports
``(frames - 1) / (newest - oldest)``. That is a true moving average over the
window: stable to read, but still reacts within a second when throughput really
changes.

The clock is injectable so tests can drive it deterministically instead of
sleeping — and so the staleness check and the rate calculation always agree on
what "now" means.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable


class FPSMeter:
    """Sliding-window FPS counter plus running timing averages."""

    def __init__(
        self,
        window: int = 30,
        stale_after: float = 2.0,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        """
        Args:
            window: how many frames the moving average spans.
            stale_after: seconds without a frame before FPS reports 0 rather
                than a stale value.
            clock: monotonic time source, in seconds.
        """
        self.window = max(2, window)
        self.stale_after = stale_after
        self._clock = clock
        self._timestamps: deque[float] = deque(maxlen=self.window)
        self._inference_ms: deque[float] = deque(maxlen=self.window)
        self.frames_processed = 0

    def tick(self, inference_ms: float = 0.0, now: float | None = None) -> float:
        """Record one processed frame and return the current FPS."""
        timestamp = self._clock() if now is None else now
        self._timestamps.append(timestamp)
        self._inference_ms.append(inference_ms)
        self.frames_processed += 1
        return self.fps

    @property
    def fps(self) -> float:
        if len(self._timestamps) < 2:
            return 0.0

        newest = self._timestamps[-1]
        # If the client stopped sending frames, report 0 rather than a stale value.
        if self._clock() - newest > self.stale_after:
            return 0.0

        elapsed = newest - self._timestamps[0]
        if elapsed <= 0.0:
            return 0.0
        return round((len(self._timestamps) - 1) / elapsed, 2)

    @property
    def avg_inference_ms(self) -> float:
        if not self._inference_ms:
            return 0.0
        return round(sum(self._inference_ms) / len(self._inference_ms), 2)

    def reset(self) -> None:
        self._timestamps.clear()
        self._inference_ms.clear()
        self.frames_processed = 0
