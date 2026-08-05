"""FastAPI application entrypoint.

Startup order matters and is enforced by the lifespan handler below:

  1. configure logging          -- so everything after this is visible
  2. create database tables     -- before anything tries to write
  3. load the YOLO model        -- in a thread; it is slow and blocking
  4. warm the model up          -- so the user's first frame is not 10x slower
  5. start background tasks     -- DB writer + idle-session sweeper

Shutdown reverses it, flushing queued detections before the process exits.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import detection, health, stats, stream
from app.core.config import settings
from app.core.logging import configure_logging, get_logger
from app.db.database import dispose_db, init_db
from app.services.detector import YOLODetector
from app.services.pipeline import FramePipeline
from app.services.session import SessionManager
from app.services.writer import writer

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Own the lifecycle of every expensive resource in the process."""
    configure_logging()
    logger.info("Starting %s v%s", settings.APP_NAME, settings.APP_VERSION)

    await init_db()

    detector = YOLODetector()
    # Loading pulls in torch and may download weights: keep it off the event loop.
    await asyncio.to_thread(detector.load)
    if settings.WARMUP_ON_STARTUP:
        await asyncio.to_thread(detector.warmup)

    sessions = SessionManager()
    pipeline = FramePipeline(detector=detector, writer=writer)

    app.state.detector = detector
    app.state.pipeline = pipeline
    app.state.sessions = sessions
    app.state.writer = writer

    await writer.start()
    await sessions.start_sweeper()

    logger.info("Ready on http://%s:%d (device=%s)", settings.HOST, settings.PORT, detector.device)
    try:
        yield
    finally:
        logger.info("Shutting down...")
        await sessions.stop_sweeper()
        await writer.stop()          # flushes anything still queued
        pipeline.shutdown()
        detector.unload()
        await dispose_db()
        logger.info("Shutdown complete")


def create_app() -> FastAPI:
    """Application factory — keeps import-time side effects out of tests."""
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=(
            "Real-time object detection API powered by Ultralytics YOLO.\n\n"
            "- `POST /api/detect` — one frame in, detections + annotated frame out\n"
            "- `WS /ws/detect` — low-latency stream for live webcam\n"
            "- `GET /api/stats/*` — history and analytics from SQLite"
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Detection-Count", "X-Detection-FPS", "X-Detection-Inference-Ms"],
    )
    # JSON responses carry base64 frames; gzip trims the metadata but leave the
    # threshold high enough that tiny responses are not compressed pointlessly.
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    app.include_router(health.router, prefix="/api")
    app.include_router(detection.router, prefix="/api")
    app.include_router(stats.router, prefix="/api")
    app.include_router(stream.router)  # /ws/detect — no /api prefix

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {
            "name": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "docs": "/docs",
            "health": "/api/health",
        }

    @app.exception_handler(ValueError)
    async def value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
        """Bad input reaches the client as 400, not as an opaque 500."""
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)}
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_config=None,  # configure_logging() already owns this
    )
