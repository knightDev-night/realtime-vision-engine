"""SQLAlchemy ORM models (SQLite)."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, Index, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    """Timezone-aware UTC now. Never use naive datetimes in stored data."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Detection(Base):
    """One detected object, at one instant.

    The three columns the project actually requires are ``timestamp``,
    ``object_name`` and ``confidence``; the rest are cheap extras that make the
    history view and the analytics endpoints far more useful.
    """

    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )
    object_name: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)

    # --- context ---------------------------------------------------------- #
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, default="default")
    track_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    class_id: Mapped[int] = mapped_column(Integer, nullable=False, default=-1)

    # Box kept in pixels so a row can be replayed/visualised later.
    x1: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    y1: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    x2: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    y2: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    __table_args__ = (
        # History views sort by time; the analytics endpoints group by class.
        Index("ix_detections_timestamp", "timestamp"),
        Index("ix_detections_object_name", "object_name"),
        Index("ix_detections_session_timestamp", "session_id", "timestamp"),
    )

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return (
            f"<Detection id={self.id} {self.object_name} "
            f"conf={self.confidence:.2f} at={self.timestamp:%H:%M:%S}>"
        )


class LineCrossing(Base):
    """A single object crossing the virtual counting line.

    Separate from ``detections`` because a crossing is a discrete *event*: one
    row per object per crossing, not one row per frame.
    """

    __tablename__ = "line_crossings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )
    object_name: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    direction: Mapped[str] = mapped_column(String(8), nullable=False)  # "up" | "down"
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, default="default")
    track_id: Mapped[int] = mapped_column(Integer, nullable=False, default=-1)

    __table_args__ = (
        Index("ix_crossings_timestamp", "timestamp"),
        Index("ix_crossings_session", "session_id", "timestamp"),
    )

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<LineCrossing {self.object_name} {self.direction} track={self.track_id}>"
