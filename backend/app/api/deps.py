"""FastAPI dependencies.

Shared singletons (detector, pipeline, session manager, writer) live on
``app.state``, set up in the lifespan handler. Reading them through dependencies
rather than module globals keeps routes testable — a test can override any of
these with a fake.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Request, WebSocket, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.database import get_db_session
from app.services.detector import YOLODetector
from app.services.pipeline import FramePipeline
from app.services.session import SessionManager
from app.services.writer import DetectionWriter


def get_detector(request: Request) -> YOLODetector:
    detector: YOLODetector | None = getattr(request.app.state, "detector", None)
    if detector is None or not detector.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded yet. Try again in a moment.",
        )
    return detector


def get_pipeline(request: Request) -> FramePipeline:
    pipeline: FramePipeline | None = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Detection pipeline is not ready.",
        )
    return pipeline


def get_session_manager(request: Request) -> SessionManager:
    return request.app.state.sessions


def get_writer(request: Request) -> DetectionWriter:
    return request.app.state.writer


# WebSocket routes get a `WebSocket`, not a `Request`, so they need their own
# accessors. Both objects expose the same `.app`.
def ws_pipeline(websocket: WebSocket) -> FramePipeline | None:
    return getattr(websocket.app.state, "pipeline", None)


def ws_session_manager(websocket: WebSocket) -> SessionManager:
    return websocket.app.state.sessions


DetectorDep = Annotated[YOLODetector, Depends(get_detector)]
PipelineDep = Annotated[FramePipeline, Depends(get_pipeline)]
SessionManagerDep = Annotated[SessionManager, Depends(get_session_manager)]
WriterDep = Annotated[DetectionWriter, Depends(get_writer)]
DbDep = Annotated[AsyncSession, Depends(get_db_session)]
