"""WebSocket streaming endpoint — the low-latency path for live webcam frames.

WHY A WEBSOCKET
---------------
At 20 FPS, plain HTTP means 20 connections/second worth of TCP + TLS + header
overhead, and each response is a fresh round trip. A WebSocket pays that cost
once and then sends bare frames both ways, which typically halves end-to-end
latency for this workload.

PROTOCOL
--------
Client -> server (JSON text frames):

    {"type": "frame",  "image": "data:image/jpeg;base64,...", "confidence": 0.4,
     "line": {...}, "return_image": true}
    {"type": "config", "confidence": 0.5, "line": {...}}
    {"type": "reset"}
    {"type": "ping"}

Server -> client:

    {"type": "ready",  "session_id": "..."}          -- sent on connect
    {"type": "result", ...DetectionResponse}
    {"type": "config", ...SessionInfo}
    {"type": "pong"}
    {"type": "error",  "detail": "...", "code": "..."}

BACKPRESSURE
------------
Webcams produce frames faster than a CPU can detect on them. If the client just
fired frames blindly, a queue would build up and the video would drift further
and further behind reality. The rule here is **one frame in flight**: the client
must wait for a result before sending the next frame (see
``frontend/src/hooks/useDetectionStream.ts``). If it misbehaves anyway, the
server-side lock in the pipeline keeps state consistent and this handler drops
frames that arrive while one is already being processed.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect
from pydantic import ValidationError
from starlette.websockets import WebSocketState

from app.core.logging import get_logger
from app.schemas.detection import (
    ControlMessage,
    DetectionRequestOptions,
    FrameMessage,
)
from app.services.pipeline import strip_data_uri

logger = get_logger(__name__)
router = APIRouter(tags=["stream"])

# Close codes (4000-4999 is the application-defined range).
WS_MODEL_UNAVAILABLE = 4503
WS_INTERNAL_ERROR = 4500


@router.websocket("/ws/detect")
async def detection_stream(
    websocket: WebSocket,
    session_id: str = Query("default", min_length=1, max_length=64),
) -> None:
    """Bidirectional detection stream for one client."""
    await websocket.accept()

    pipeline = getattr(websocket.app.state, "pipeline", None)
    detector = getattr(websocket.app.state, "detector", None)
    if pipeline is None or detector is None or not detector.is_loaded:
        await _send(websocket, {"type": "error", "code": "model_unavailable",
                                "detail": "Model is still loading. Retry shortly."})
        await websocket.close(code=WS_MODEL_UNAVAILABLE)
        return

    sessions = websocket.app.state.sessions
    session = await sessions.get_or_create(session_id)

    await _send(
        websocket,
        {
            "type": "ready",
            "session_id": session_id,
            "model": detector.model_name,
            "device": detector.device,
            "classes": detector.class_names,
        },
    )
    logger.info("WebSocket connected: session=%s", session_id)

    # Guards against a client that ignores backpressure and floods us.
    busy = asyncio.Lock()

    try:
        while True:
            raw = await websocket.receive_text()

            try:
                message: dict[str, Any] = json.loads(raw)
            except json.JSONDecodeError:
                await _error(websocket, "Malformed JSON", "bad_json")
                continue

            kind = message.get("type")

            if kind == "frame":
                if busy.locked():
                    # Already processing: drop this frame rather than queue it.
                    # Showing a fresh frame late is worse than skipping one.
                    await _send(websocket, {"type": "dropped", "reason": "busy"})
                    continue
                async with busy:
                    await _handle_frame(websocket, message, pipeline, session)

            elif kind == "config":
                await _handle_config(websocket, message, session)

            elif kind == "reset":
                session.reset()
                await _send(websocket, {"type": "config", **session.info().model_dump(mode="json")})

            elif kind == "ping":
                await _send(websocket, {"type": "pong"})

            else:
                await _error(websocket, f"Unknown message type: {kind!r}", "unknown_type")

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected: session=%s", session_id)
    except Exception:
        logger.exception("WebSocket error on session %s", session_id)
        if websocket.client_state is WebSocketState.CONNECTED:
            await websocket.close(code=WS_INTERNAL_ERROR)


async def _handle_frame(
    websocket: WebSocket,
    message: dict[str, Any],
    pipeline: Any,
    session: Any,
) -> None:
    try:
        frame_message = FrameMessage.model_validate(message)
    except ValidationError as exc:
        await _error(websocket, f"Invalid frame message: {exc.error_count()} problem(s)", "invalid_frame")
        return

    try:
        frame_bytes = strip_data_uri(frame_message.image)
    except ValueError as exc:
        await _error(websocket, str(exc), "bad_image")
        return

    options = DetectionRequestOptions(
        session_id=session.session_id,
        confidence=frame_message.confidence,
        iou=frame_message.iou,
        classes=frame_message.classes,
        return_image=frame_message.return_image,
        line=frame_message.line,
    )

    try:
        result = await pipeline.process(frame_bytes, session, options)
    except ValueError as exc:
        await _error(websocket, str(exc), "bad_frame")
        return
    except Exception:
        logger.exception("Frame processing failed for session %s", session.session_id)
        await _error(websocket, "Detection failed", "detection_failed")
        return

    await _send(websocket, {"type": "result", **result.model_dump(mode="json")})


async def _handle_config(websocket: WebSocket, message: dict[str, Any], session: Any) -> None:
    try:
        control = ControlMessage.model_validate(message)
    except ValidationError as exc:
        await _error(websocket, f"Invalid config message: {exc.error_count()} problem(s)", "invalid_config")
        return

    session.configure(
        line=control.line,
        confidence=control.confidence,
        iou=control.iou,
        return_image=control.return_image,
    )
    await _send(websocket, {"type": "config", **session.info().model_dump(mode="json")})


async def _send(websocket: WebSocket, payload: dict[str, Any]) -> None:
    """Send JSON, tolerating a client that vanished mid-write."""
    if websocket.client_state is not WebSocketState.CONNECTED:
        return
    try:
        await websocket.send_text(json.dumps(payload, default=str))
    except (WebSocketDisconnect, RuntimeError):
        logger.debug("Send skipped: socket already closed")


async def _error(websocket: WebSocket, detail: str, code: str) -> None:
    await _send(websocket, {"type": "error", "detail": detail, "code": code})
