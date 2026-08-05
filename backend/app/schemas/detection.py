"""Pydantic schemas — the wire contract between backend and frontend.

Keeping these in one place means the TypeScript types in
``frontend/src/types/api.ts`` have a single source of truth to mirror.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field


def _ensure_utc(value: datetime) -> datetime:
    """Guarantee a timezone-aware UTC datetime.

    SQLite has no native datetime type, so SQLAlchemy hands back **naive**
    values even for ``DateTime(timezone=True)`` columns. Serialised naive, they
    reach the browser without a ``Z``/offset suffix — and JavaScript's ``new
    Date()`` parses a bare ISO string as *local* time. A detection one minute
    old then renders as hours old, silently, by exactly the viewer's UTC offset.

    Tagging the value here fixes every endpoint at once, whatever produced it.
    """
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


#: A datetime that is always serialised with an explicit UTC offset.
UtcDatetime = Annotated[datetime, AfterValidator(_ensure_utc)]


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
class BoundingBox(BaseModel):
    """Axis-aligned box in **pixel** coordinates of the original frame.

    YOLO natively predicts ``(cx, cy, w, h)``; Ultralytics converts that to the
    ``xyxy`` corner format used here, which is what drawing code wants.
    """

    x1: float = Field(..., description="Left edge, pixels")
    y1: float = Field(..., description="Top edge, pixels")
    x2: float = Field(..., description="Right edge, pixels")
    y2: float = Field(..., description="Bottom edge, pixels")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)


class Point(BaseModel):
    """A point in **normalised** coordinates (0.0-1.0), resolution independent."""

    x: float = Field(..., ge=0.0, le=1.0)
    y: float = Field(..., ge=0.0, le=1.0)


class LineConfig(BaseModel):
    """The virtual counting line, stored normalised so it survives resolution changes."""

    start: Point = Field(default_factory=lambda: Point(x=0.0, y=0.55))
    end: Point = Field(default_factory=lambda: Point(x=1.0, y=0.55))
    enabled: bool = True


# --------------------------------------------------------------------------- #
# Detections
# --------------------------------------------------------------------------- #
class Detection(BaseModel):
    """One object found in one frame."""

    class_id: int = Field(..., description="COCO class index, 0-79")
    class_name: str = Field(..., description="Human-readable label, e.g. 'person'")
    confidence: float = Field(..., ge=0.0, le=1.0)
    box: BoundingBox
    track_id: int | None = Field(
        default=None, description="Stable id across frames, assigned by the tracker"
    )


class ClassCount(BaseModel):
    class_name: str
    count: int


class LineCounts(BaseModel):
    """Crossing tallies for the virtual line, split by direction."""

    # direction "a" = crossing from the left/top side to the right/bottom side
    # of the line vector, "b" = the opposite. See services/line_counter.py.
    up: dict[str, int] = Field(default_factory=dict, description="Per-class count, direction A")
    down: dict[str, int] = Field(default_factory=dict, description="Per-class count, direction B")
    total: dict[str, int] = Field(default_factory=dict, description="Per-class count, both directions")
    grand_total: int = 0


class PerformanceStats(BaseModel):
    """Timing breakdown, all in milliseconds unless stated otherwise."""

    fps: float = Field(..., description="Smoothed frames per second measured server-side")
    inference_ms: float = Field(..., description="Model forward pass only")
    preprocess_ms: float = Field(..., description="Decode + letterbox + normalise")
    postprocess_ms: float = Field(..., description="NMS + box decoding")
    annotate_ms: float = Field(..., description="Drawing + JPEG encode")
    total_ms: float = Field(..., description="End-to-end server time for this frame")
    frames_processed: int = 0


class DetectionResponse(BaseModel):
    """What the client gets back for every submitted frame."""

    session_id: str
    frame_id: int
    timestamp: UtcDatetime
    width: int = Field(..., description="Original frame width in pixels")
    height: int = Field(..., description="Original frame height in pixels")
    detections: list[Detection]
    counts: list[ClassCount] = Field(
        default_factory=list, description="Objects present in THIS frame, per class"
    )
    line_counts: LineCounts = Field(default_factory=LineCounts)
    performance: PerformanceStats
    annotated_image: str | None = Field(
        default=None,
        description="Server-rendered frame as a data URI (data:image/jpeg;base64,...)",
    )


class DetectionRequestOptions(BaseModel):
    """Per-frame knobs the client may send along with the image."""

    session_id: str = Field(default="default", min_length=1, max_length=64)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    iou: float | None = Field(default=None, ge=0.0, le=1.0)
    classes: list[int] | None = Field(
        default=None, description="Restrict detection to these COCO class ids"
    )
    return_image: bool = Field(
        default=True, description="Set false to skip server-side annotation (saves bandwidth)"
    )
    line: LineConfig | None = None


class FrameMessage(DetectionRequestOptions):
    """WebSocket payload: options plus the frame itself as base64."""

    type: Literal["frame"] = "frame"
    image: str = Field(..., description="Base64 JPEG/PNG, with or without a data-URI prefix")


class ControlMessage(BaseModel):
    """WebSocket payload for non-frame commands."""

    type: Literal["config", "reset", "ping"]
    line: LineConfig | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    iou: float | None = Field(default=None, ge=0.0, le=1.0)
    return_image: bool | None = None


class ErrorMessage(BaseModel):
    type: Literal["error"] = "error"
    detail: str
    code: str = "error"


# --------------------------------------------------------------------------- #
# History / analytics
# --------------------------------------------------------------------------- #
class DetectionRecord(BaseModel):
    """A persisted detection row."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    timestamp: UtcDatetime
    object_name: str
    confidence: float
    session_id: str
    track_id: int | None = None


class DetectionPage(BaseModel):
    items: list[DetectionRecord]
    total: int
    limit: int
    offset: int


class ClassSummary(BaseModel):
    object_name: str
    total: int
    avg_confidence: float
    max_confidence: float
    first_seen: UtcDatetime
    last_seen: UtcDatetime


class TimeBucket(BaseModel):
    bucket: UtcDatetime
    count: int


class StatsSummary(BaseModel):
    total_detections: int
    unique_classes: int
    by_class: list[ClassSummary]
    since: UtcDatetime | None = None


class SessionInfo(BaseModel):
    session_id: str
    frames_processed: int
    fps: float
    line: LineConfig
    line_counts: LineCounts
    active_tracks: int
    created_at: UtcDatetime
    last_seen_at: UtcDatetime


class ModelInfo(BaseModel):
    name: str
    task: str
    device: str
    image_size: int
    class_names: dict[int, str]
    num_classes: int
    warmed_up: bool


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    model_loaded: bool
    database_ready: bool
    uptime_seconds: float
