"""Detection endpoints (HTTP).

``POST /api/detect`` is the simple, universally-compatible path: send one frame,
get one result. It is what the "REST" mode of the dashboard uses and the easiest
way to test the backend with curl or Postman.

For a live webcam the WebSocket in ``stream.py`` is better — it avoids paying
TCP + TLS + header overhead 20 times a second.
"""

from __future__ import annotations

import base64
import json

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile, status

from app.api.deps import PipelineDep, SessionManagerDep
from app.core.logging import get_logger
from app.schemas.detection import (
    DetectionRequestOptions,
    DetectionResponse,
    LineConfig,
    SessionInfo,
)
from app.services.pipeline import strip_data_uri

logger = get_logger(__name__)
router = APIRouter(prefix="/detect", tags=["detection"])


@router.post(
    "",
    response_model=DetectionResponse,
    summary="Detect objects in a single uploaded frame",
)
async def detect_frame(
    pipeline: PipelineDep,
    sessions: SessionManagerDep,
    file: UploadFile = File(..., description="JPEG or PNG frame"),
    session_id: str = Form("default"),
    confidence: float | None = Form(None, ge=0.0, le=1.0),
    iou: float | None = Form(None, ge=0.0, le=1.0),
    return_image: bool = Form(True),
    classes: str | None = Form(None, description="Comma-separated COCO class ids, e.g. '0,2,3'"),
    line: str | None = Form(None, description="JSON LineConfig object"),
) -> DetectionResponse:
    """Run detection, tracking and line counting on one frame.

    Multipart form fields are used rather than a JSON body so the image travels
    as raw bytes instead of base64 (which would inflate it by ~33%).
    """
    payload = await file.read()
    if not payload:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Uploaded file is empty")

    options = DetectionRequestOptions(
        session_id=session_id,
        confidence=confidence,
        iou=iou,
        return_image=return_image,
        classes=_parse_classes(classes),
        line=_parse_line(line),
    )

    session = await sessions.get_or_create(options.session_id)
    try:
        return await pipeline.process(payload, session, options)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except Exception as exc:
        logger.exception("Detection failed for session %s", options.session_id)
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR, "Detection failed"
        ) from exc


@router.post(
    "/base64",
    response_model=DetectionResponse,
    summary="Detect objects in a base64-encoded frame",
)
async def detect_base64(
    body: dict,
    pipeline: PipelineDep,
    sessions: SessionManagerDep,
) -> DetectionResponse:
    """JSON alternative to the multipart endpoint.

    Body: ``{"image": "data:image/jpeg;base64,...", "session_id": "...", ...}``
    Convenient from a browser, since a canvas gives you a data URI directly.
    """
    image = body.get("image")
    if not isinstance(image, str) or not image:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Field 'image' is required")

    options = DetectionRequestOptions(
        session_id=str(body.get("session_id") or "default"),
        confidence=body.get("confidence"),
        iou=body.get("iou"),
        return_image=bool(body.get("return_image", True)),
        classes=body.get("classes"),
        line=LineConfig.model_validate(body["line"]) if body.get("line") else None,
    )

    try:
        frame_bytes = strip_data_uri(image)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    session = await sessions.get_or_create(options.session_id)
    try:
        return await pipeline.process(frame_bytes, session, options)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except Exception as exc:
        logger.exception("Detection failed for session %s", options.session_id)
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Detection failed") from exc


@router.post(
    "/image",
    summary="Detect and return the annotated JPEG directly",
    response_class=Response,
    responses={200: {"content": {"image/jpeg": {}}, "description": "Annotated frame"}},
)
async def detect_to_image(
    pipeline: PipelineDep,
    sessions: SessionManagerDep,
    file: UploadFile = File(...),
    session_id: str = Form("default"),
    confidence: float | None = Form(None, ge=0.0, le=1.0),
) -> Response:
    """Return the annotated frame as an image, handy for ``curl -o out.jpg``.

    Detection metadata is exposed through ``X-Detection-*`` response headers.
    """
    payload = await file.read()
    if not payload:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Uploaded file is empty")

    options = DetectionRequestOptions(
        session_id=session_id, confidence=confidence, return_image=True
    )
    session = await sessions.get_or_create(session_id)

    try:
        result = await pipeline.process(payload, session, options)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    if not result.annotated_image:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Annotation unavailable")

    jpeg = base64.b64decode(result.annotated_image.split("base64,", 1)[1])
    return Response(
        content=jpeg,
        media_type="image/jpeg",
        headers={
            "X-Detection-Count": str(len(result.detections)),
            "X-Detection-FPS": f"{result.performance.fps:.2f}",
            "X-Detection-Inference-Ms": f"{result.performance.inference_ms:.2f}",
        },
    )


# --------------------------------------------------------------------------- #
# Session management
# --------------------------------------------------------------------------- #
@router.get("/sessions", response_model=list[SessionInfo], summary="List active sessions")
async def list_sessions(sessions: SessionManagerDep) -> list[SessionInfo]:
    return [s.info() for s in await sessions.all()]


@router.get("/sessions/{session_id}", response_model=SessionInfo, summary="Inspect one session")
async def get_session(session_id: str, sessions: SessionManagerDep) -> SessionInfo:
    session = await sessions.get(session_id)
    if session is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No active session '{session_id}'")
    return session.info()


@router.post(
    "/sessions/{session_id}/reset",
    response_model=SessionInfo,
    summary="Reset tracking and counters for a session",
)
async def reset_session(session_id: str, sessions: SessionManagerDep) -> SessionInfo:
    """Zero the line counts, clear tracks, restart the FPS window.

    The configured line position is kept — only the tallies reset.
    """
    session = await sessions.get_or_create(session_id)
    session.reset()
    return session.info()


@router.put(
    "/sessions/{session_id}/line",
    response_model=SessionInfo,
    summary="Move the virtual counting line",
)
async def set_line(session_id: str, line: LineConfig, sessions: SessionManagerDep) -> SessionInfo:
    session = await sessions.get_or_create(session_id)
    session.configure(line=line)
    return session.info()


@router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a session",
)
async def delete_session(session_id: str, sessions: SessionManagerDep) -> Response:
    await sessions.drop(session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --------------------------------------------------------------------------- #
# Form parsing helpers
# --------------------------------------------------------------------------- #
def _parse_classes(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    try:
        return [int(part) for part in raw.split(",") if part.strip()]
    except ValueError as exc:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "'classes' must be comma-separated integers, e.g. '0,2,3'",
        ) from exc


def _parse_line(raw: str | None) -> LineConfig | None:
    if not raw:
        return None
    try:
        return LineConfig.model_validate(json.loads(raw))
    except Exception as exc:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY, f"Invalid 'line' JSON: {exc}"
        ) from exc
