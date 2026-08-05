"""Data-access layer.

All SQL lives here so routes stay thin and the queries are testable in isolation.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import Integer, cast, delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Detection, LineCrossing
from app.schemas.detection import (
    ClassSummary,
    DetectionRecord,
    StatsSummary,
    TimeBucket,
)


# --------------------------------------------------------------------------- #
# Writes
# --------------------------------------------------------------------------- #
async def bulk_insert_detections(
    session: AsyncSession, rows: Sequence[dict[str, Any]]
) -> int:
    """Insert many detection rows in one round trip.

    ``execute(insert, [dicts])`` maps to SQLAlchemy's fast executemany path,
    which is roughly an order of magnitude cheaper than ORM object inserts.
    """
    if not rows:
        return 0
    await session.execute(Detection.__table__.insert(), list(rows))
    await session.commit()
    return len(rows)


async def bulk_insert_crossings(
    session: AsyncSession, rows: Sequence[dict[str, Any]]
) -> int:
    if not rows:
        return 0
    await session.execute(LineCrossing.__table__.insert(), list(rows))
    await session.commit()
    return len(rows)


# --------------------------------------------------------------------------- #
# Reads
# --------------------------------------------------------------------------- #
async def list_detections(
    session: AsyncSession,
    *,
    limit: int = 50,
    offset: int = 0,
    object_name: str | None = None,
    session_id: str | None = None,
    min_confidence: float | None = None,
    since: datetime | None = None,
) -> tuple[list[DetectionRecord], int]:
    """Paginated, filterable detection history (newest first)."""
    filters = []
    if object_name:
        filters.append(Detection.object_name == object_name)
    if session_id:
        filters.append(Detection.session_id == session_id)
    if min_confidence is not None:
        filters.append(Detection.confidence >= min_confidence)
    if since is not None:
        filters.append(Detection.timestamp >= since)

    total = await session.scalar(
        select(func.count()).select_from(Detection).where(*filters)
    )

    result = await session.execute(
        select(Detection)
        .where(*filters)
        .order_by(Detection.timestamp.desc(), Detection.id.desc())
        .limit(limit)
        .offset(offset)
    )
    items = [DetectionRecord.model_validate(row) for row in result.scalars().all()]
    return items, int(total or 0)


async def summarise(
    session: AsyncSession,
    *,
    session_id: str | None = None,
    since: datetime | None = None,
) -> StatsSummary:
    """Aggregate counts / confidences grouped by class."""
    filters = []
    if session_id:
        filters.append(Detection.session_id == session_id)
    if since is not None:
        filters.append(Detection.timestamp >= since)

    result = await session.execute(
        select(
            Detection.object_name,
            func.count().label("total"),
            func.avg(Detection.confidence).label("avg_confidence"),
            func.max(Detection.confidence).label("max_confidence"),
            func.min(Detection.timestamp).label("first_seen"),
            func.max(Detection.timestamp).label("last_seen"),
        )
        .where(*filters)
        .group_by(Detection.object_name)
        .order_by(func.count().desc())
    )

    by_class = [
        ClassSummary(
            object_name=row.object_name,
            total=int(row.total),
            avg_confidence=round(float(row.avg_confidence or 0.0), 4),
            max_confidence=round(float(row.max_confidence or 0.0), 4),
            first_seen=_as_utc(row.first_seen),
            last_seen=_as_utc(row.last_seen),
        )
        for row in result.all()
    ]

    return StatsSummary(
        total_detections=sum(item.total for item in by_class),
        unique_classes=len(by_class),
        by_class=by_class,
        since=since,
    )


async def timeline(
    session: AsyncSession,
    *,
    minutes: int = 60,
    bucket_seconds: int = 60,
    session_id: str | None = None,
) -> list[TimeBucket]:
    """Detections per time bucket, for the dashboard's activity chart.

    SQLite has no ``date_trunc``, so we floor the epoch seconds arithmetically:
    ``bucket = floor(epoch / size) * size``.
    """
    since = datetime.now(timezone.utc) - timedelta(minutes=minutes)
    filters = [Detection.timestamp >= since]
    if session_id:
        filters.append(Detection.session_id == session_id)

    epoch = cast(func.strftime("%s", Detection.timestamp), Integer)
    bucket = cast(epoch / bucket_seconds, Integer) * bucket_seconds

    result = await session.execute(
        select(bucket.label("bucket"), func.count().label("count"))
        .where(*filters)
        .group_by("bucket")
        .order_by("bucket")
    )
    return [
        TimeBucket(
            bucket=datetime.fromtimestamp(int(row.bucket), tz=timezone.utc),
            count=int(row.count),
        )
        for row in result.all()
    ]


async def crossing_totals(
    session: AsyncSession, *, session_id: str | None = None
) -> dict[str, dict[str, int]]:
    """Persisted line-crossing totals, ``{object_name: {direction: count}}``."""
    filters = []
    if session_id:
        filters.append(LineCrossing.session_id == session_id)

    result = await session.execute(
        select(
            LineCrossing.object_name,
            LineCrossing.direction,
            func.count().label("count"),
        )
        .where(*filters)
        .group_by(LineCrossing.object_name, LineCrossing.direction)
    )

    totals: dict[str, dict[str, int]] = {}
    for row in result.all():
        totals.setdefault(row.object_name, {})[row.direction] = int(row.count)
    return totals


# --------------------------------------------------------------------------- #
# Maintenance
# --------------------------------------------------------------------------- #
async def purge(
    session: AsyncSession,
    *,
    session_id: str | None = None,
    older_than: datetime | None = None,
) -> int:
    """Delete detection + crossing rows. Returns the number of detections removed."""
    det_filters = []
    cross_filters = []
    if session_id:
        det_filters.append(Detection.session_id == session_id)
        cross_filters.append(LineCrossing.session_id == session_id)
    if older_than is not None:
        det_filters.append(Detection.timestamp < older_than)
        cross_filters.append(LineCrossing.timestamp < older_than)

    result = await session.execute(delete(Detection).where(*det_filters))
    await session.execute(delete(LineCrossing).where(*cross_filters))
    await session.commit()
    return int(result.rowcount or 0)


def _as_utc(value: datetime | str | None) -> datetime:
    """SQLite returns naive datetimes (and sometimes strings); normalise to UTC."""
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)
