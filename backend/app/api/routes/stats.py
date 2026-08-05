"""Analytics endpoints backed by the SQLite detection history."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Query, Response, status

from app.api.deps import DbDep, SessionManagerDep, WriterDep
from app.db import repository
from app.schemas.detection import DetectionPage, StatsSummary, TimeBucket

router = APIRouter(prefix="/stats", tags=["stats"])


@router.get("/detections", response_model=DetectionPage, summary="Paginated detection history")
async def detection_history(
    db: DbDep,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    object_name: str | None = Query(None, description="Filter by class, e.g. 'person'"),
    session_id: str | None = Query(None),
    min_confidence: float | None = Query(None, ge=0.0, le=1.0),
    minutes: int | None = Query(None, ge=1, le=10_080, description="Only the last N minutes"),
) -> DetectionPage:
    since = _minutes_ago(minutes)
    items, total = await repository.list_detections(
        db,
        limit=limit,
        offset=offset,
        object_name=object_name,
        session_id=session_id,
        min_confidence=min_confidence,
        since=since,
    )
    return DetectionPage(items=items, total=total, limit=limit, offset=offset)


@router.get("/summary", response_model=StatsSummary, summary="Totals grouped by class")
async def summary(
    db: DbDep,
    session_id: str | None = Query(None),
    minutes: int | None = Query(None, ge=1, le=10_080),
) -> StatsSummary:
    return await repository.summarise(db, session_id=session_id, since=_minutes_ago(minutes))


@router.get("/timeline", response_model=list[TimeBucket], summary="Detections over time")
async def timeline(
    db: DbDep,
    minutes: int = Query(60, ge=1, le=1440),
    bucket_seconds: int = Query(60, ge=1, le=3600),
    session_id: str | None = Query(None),
) -> list[TimeBucket]:
    """Bucketed counts for the dashboard's activity sparkline."""
    return await repository.timeline(
        db, minutes=minutes, bucket_seconds=bucket_seconds, session_id=session_id
    )


@router.get("/crossings", summary="Persisted line-crossing totals")
async def crossings(db: DbDep, session_id: str | None = Query(None)) -> dict[str, dict[str, int]]:
    """Crossing counts read back from the database.

    Unlike the live counts on a session, these survive restarts and page
    reloads, since every crossing is written as its own row.
    """
    return await repository.crossing_totals(db, session_id=session_id)


@router.get("/live", summary="In-memory stats for all active sessions")
async def live_stats(sessions: SessionManagerDep, writer: WriterDep) -> dict:
    """Snapshot of runtime state — no database access, so it is always cheap."""
    active = await sessions.all()
    return {
        "sessions": [session.info().model_dump(mode="json") for session in active],
        "active_sessions": len(active),
        "writer": {
            "queued": writer.queue_size,
            "rows_written": writer.rows_written,
            "rows_dropped": writer.rows_dropped,
        },
    }


@router.delete(
    "/detections",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete detection history",
)
async def purge_history(
    db: DbDep,
    session_id: str | None = Query(None, description="Limit deletion to one session"),
    older_than_minutes: int | None = Query(
        None, ge=1, description="Only delete rows older than this"
    ),
) -> Response:
    """Clear stored detections and crossings.

    With no parameters this deletes **everything** — it is exposed because a
    demo dashboard needs a reset button, not because unguarded deletes are a
    good idea. Put it behind authentication before deploying anywhere real.
    """
    await repository.purge(db, session_id=session_id, older_than=_minutes_ago(older_than_minutes))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _minutes_ago(minutes: int | None) -> datetime | None:
    if minutes is None:
        return None
    return datetime.now(timezone.utc) - timedelta(minutes=minutes)
