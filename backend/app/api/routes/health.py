"""Health and model-introspection endpoints."""

from __future__ import annotations

import time

from fastapi import APIRouter, Request

from app.core.config import settings
from app.db.database import ping_db
from app.schemas.detection import HealthResponse, ModelInfo

router = APIRouter(tags=["system"])

_STARTED_AT = time.monotonic()


@router.get("/health", response_model=HealthResponse, summary="Liveness / readiness probe")
async def health(request: Request) -> HealthResponse:
    """Report whether the model and the database are usable.

    Used by Docker's ``HEALTHCHECK`` and by the frontend's connection banner.
    """
    detector = getattr(request.app.state, "detector", None)
    model_loaded = bool(detector and detector.is_loaded)
    database_ready = await ping_db()

    return HealthResponse(
        status="ok" if (model_loaded and database_ready) else "degraded",
        version=settings.APP_VERSION,
        model_loaded=model_loaded,
        database_ready=database_ready,
        uptime_seconds=round(time.monotonic() - _STARTED_AT, 1),
    )


@router.get("/model", response_model=ModelInfo, summary="Loaded model details")
async def model_info(request: Request) -> ModelInfo:
    """Expose the class list so the frontend can build its class filter."""
    detector = request.app.state.detector
    names = detector.class_names
    return ModelInfo(
        name=detector.model_name,
        task=detector.task,
        device=detector.device,
        image_size=detector.image_size,
        class_names=names,
        num_classes=len(names),
        warmed_up=detector.is_warmed_up,
    )
