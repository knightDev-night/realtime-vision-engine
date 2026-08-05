"""YOLO detector — the heart of the application.

This module wraps Ultralytics' ``YOLO`` class in a small, thread-safe service.

WHAT YOLO DOES, IN ONE PARAGRAPH
--------------------------------
YOLO ("You Only Look Once") is a *single-stage* object detector. Older detectors
(R-CNN and friends) worked in two stages: first propose regions that might hold
an object, then classify each region -- slow, because the classifier runs
hundreds of times per image. YOLO instead pushes the whole image through one
convolutional network **once** and, for every cell of a coarse output grid,
directly predicts box coordinates + an objectness score + class scores. One
forward pass, thousands of candidate boxes, then Non-Maximum Suppression (NMS)
prunes the duplicates. That is why it runs in real time.

THE FIVE STAGES OF ONE `model.predict()` CALL
---------------------------------------------
1. **Pre-process** -- BGR numpy frame -> letterbox-resize to ``imgsz`` (keeping
   aspect ratio, padding the rest with grey) -> transpose HWC->CHW -> scale
   0-255 into 0.0-1.0 floats -> add a batch dimension.
2. **Forward pass** -- the tensor goes through backbone (feature extraction),
   neck (multi-scale feature fusion, FPN/PAN) and head (the prediction layers).
   Output: a big tensor of candidate boxes at three scales.
3. **Post-process** -- filter by confidence, then NMS by IoU, then map the boxes
   from letterboxed coordinates back to the original frame's pixel space.
4. **Results** -- Ultralytics returns a ``Results`` object with ``.boxes.xyxy``,
   ``.boxes.conf``, ``.boxes.cls``.
5. **Us** -- we convert that into plain ``Detection`` pydantic models.

See ``docs/YOLO_EXPLAINED.md`` for the long version.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.core.config import settings
from app.core.logging import get_logger
from app.schemas.detection import BoundingBox, Detection

logger = get_logger(__name__)


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is attempted before ``load()`` succeeded."""


@dataclass(slots=True)
class InferenceResult:
    """Detections plus the timing breakdown Ultralytics reports for one frame."""

    detections: list[Detection]
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0
    frame_shape: tuple[int, int] = (0, 0)  # (height, width)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def total_ms(self) -> float:
        return self.preprocess_ms + self.inference_ms + self.postprocess_ms


def resolve_device(requested: str) -> str:
    """Turn ``"auto"`` into the best device actually available on this machine.

    Priority: CUDA (NVIDIA GPU) > MPS (Apple Silicon) > CPU.
    """
    if requested and requested.lower() != "auto":
        return requested

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:  # pragma: no cover - torch should always import
        logger.warning("Could not probe torch devices; falling back to CPU", exc_info=True)
    return "cpu"


class YOLODetector:
    """Thread-safe wrapper around a single Ultralytics model instance.

    Why a *single* instance shared across requests: the weights are ~6 MB and
    loading takes ~1s, so one model serves everybody. PyTorch releases the GIL
    during the forward pass, which means several worker threads can genuinely
    run inference in parallel.

    Why we call ``predict()`` and never ``track()``: Ultralytics' built-in
    trackers keep *mutable state on the model object*. With concurrent webcam
    sessions sharing one model that state would be interleaved between users and
    the track ids would be nonsense. We therefore keep the model stateless and
    run our own per-session tracker (``app/services/tracker.py``).
    """

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        image_size: int | None = None,
    ) -> None:
        self.model_name = model_name or settings.MODEL_NAME
        self.device = resolve_device(device or settings.DEVICE)
        self.image_size = image_size or settings.IMAGE_SIZE

        self._model: Any | None = None
        self._class_names: dict[int, str] = {}
        self._load_lock = threading.Lock()
        self._warmed_up = False

    # ------------------------------------------------------------- lifecycle #
    def load(self) -> None:
        """Download (first run only) and load the weights. Blocking — call in a thread."""
        if self._model is not None:
            return

        with self._load_lock:
            if self._model is not None:  # re-check: another thread may have won
                return

            from ultralytics import YOLO  # imported lazily: it pulls in torch

            settings.MODEL_DIR.mkdir(parents=True, exist_ok=True)

            # Ultralytics resolves a bare name like "yolov8n.pt" against the CWD
            # and downloads it there if missing. We point it at MODEL_DIR so the
            # weights land in a predictable, Docker-volume-friendly place.
            local_path = settings.model_path
            target = str(local_path) if local_path.exists() else self.model_name

            started = time.perf_counter()
            logger.info("Loading YOLO model %r on device %r", target, self.device)
            model = YOLO(target)
            model.to(self.device)

            # `model.names` maps class index -> label, e.g. {0: 'person', 2: 'car'}.
            # For the COCO-pretrained checkpoints this is the 80-class COCO list.
            self._class_names = {int(k): str(v) for k, v in model.names.items()}
            self._model = model

            logger.info(
                "Model loaded in %.2fs (%d classes, task=%s)",
                time.perf_counter() - started,
                len(self._class_names),
                getattr(model, "task", "detect"),
            )

            self._persist_weights(local_path)

    def _persist_weights(self, local_path: Path) -> None:
        """Move auto-downloaded weights into MODEL_DIR so we download only once.

        Ultralytics resolves a bare name like ``yolov8n.pt`` against the current
        working directory and downloads it there. We *move* rather than copy it
        so a fresh setup does not leave a redundant multi-megabyte duplicate
        sitting in ``backend/``.
        """
        downloaded = Path.cwd() / self.model_name
        if not downloaded.exists() or downloaded.resolve() == local_path.resolve():
            return

        try:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            if local_path.exists():
                # Already cached from an earlier run — just drop the stray copy.
                downloaded.unlink()
                logger.debug("Removed redundant download at %s", downloaded)
                return

            downloaded.replace(local_path)
            logger.info("Cached weights at %s", local_path)
        except OSError:
            # Never fail startup over a caching optimisation; the model is loaded.
            logger.warning("Could not cache weights to %s", local_path, exc_info=True)

    def warmup(self) -> None:
        """Run one throwaway inference on a black frame.

        The first forward pass is always much slower: CUDA context creation,
        cuDNN algorithm autotuning and lazy memory allocation all happen then.
        Doing it at startup keeps the user's first real frame fast.
        """
        if self._model is None:
            raise ModelNotLoadedError("Call load() before warmup()")
        if self._warmed_up:
            return

        blank = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        started = time.perf_counter()
        self.predict(blank)
        self._warmed_up = True
        logger.info("Warm-up inference finished in %.0f ms", (time.perf_counter() - started) * 1000)

    def unload(self) -> None:
        """Release the model and any GPU memory it holds."""
        self._model = None
        self._warmed_up = False
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # pragma: no cover
            pass

    # ---------------------------------------------------------------- state #
    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def is_warmed_up(self) -> bool:
        return self._warmed_up

    @property
    def class_names(self) -> dict[int, str]:
        return dict(self._class_names)

    @property
    def task(self) -> str:
        return str(getattr(self._model, "task", "detect")) if self._model else "unknown"

    def class_ids_for(self, names: Sequence[str]) -> list[int]:
        """Map class names to their model indices, ignoring unknown names."""
        wanted = {name.lower() for name in names}
        return [idx for idx, label in self._class_names.items() if label.lower() in wanted]

    # ------------------------------------------------------------ inference #
    def predict(
        self,
        frame: np.ndarray,
        *,
        confidence: float | None = None,
        iou: float | None = None,
        classes: Sequence[int] | None = None,
        max_detections: int | None = None,
    ) -> InferenceResult:
        """Detect objects in one BGR frame. Blocking / CPU-bound.

        Args:
            frame: ``HxWx3`` uint8 image in **BGR** order (OpenCV's convention).
            confidence: minimum score to keep a box. Higher = fewer, surer boxes.
            iou: NMS overlap threshold. Two boxes of the same class overlapping
                more than this are treated as duplicates and the weaker one is
                dropped. Lower = more aggressive de-duplication.
            classes: restrict output to these class ids (filtering happens
                *inside* post-processing, so it is cheaper than filtering after).
            max_detections: hard cap on boxes returned per frame.
        """
        if self._model is None:
            raise ModelNotLoadedError("Model is not loaded")
        if frame is None or frame.size == 0:
            raise ValueError("Empty frame passed to predict()")

        conf = settings.CONFIDENCE_THRESHOLD if confidence is None else confidence
        nms_iou = settings.IOU_THRESHOLD if iou is None else iou
        max_det = max_detections or settings.MAX_DETECTIONS

        results = self._model.predict(
            source=frame,
            imgsz=self.image_size,
            conf=conf,
            iou=nms_iou,
            classes=list(classes) if classes else None,
            max_det=max_det,
            device=self.device,
            half=settings.HALF_PRECISION and self.device.startswith("cuda"),
            verbose=False,   # Ultralytics otherwise prints a line per frame
            stream=False,
        )
        result = results[0]

        return InferenceResult(
            detections=self._to_detections(result),
            preprocess_ms=float(result.speed.get("preprocess", 0.0)),
            inference_ms=float(result.speed.get("inference", 0.0)),
            postprocess_ms=float(result.speed.get("postprocess", 0.0)),
            frame_shape=(frame.shape[0], frame.shape[1]),
        )

    def _to_detections(self, result: Any) -> list[Detection]:
        """Convert an Ultralytics ``Results`` object into our schema.

        ``result.boxes`` holds parallel tensors:
          * ``xyxy`` -- (N, 4) corner coordinates already rescaled to the
            *original* frame, not the letterboxed one.
          * ``conf`` -- (N,) confidence in 0..1 (objectness x class probability).
          * ``cls``  -- (N,) class indices as floats.
        We pull them to the CPU once as numpy arrays rather than indexing the
        tensors N times, which would be far slower.
        """
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)

        detections: list[Detection] = []
        for (x1, y1, x2, y2), conf, class_id in zip(xyxy, confs, class_ids, strict=True):
            detections.append(
                Detection(
                    class_id=int(class_id),
                    class_name=self._class_names.get(int(class_id), f"class_{int(class_id)}"),
                    confidence=round(float(conf), 4),
                    box=BoundingBox(
                        x1=round(float(x1), 2),
                        y1=round(float(y1), 2),
                        x2=round(float(x2), 2),
                        y2=round(float(y2), 2),
                    ),
                )
            )

        # Strongest first: nicer for the UI and for any "top N" logic downstream.
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections


# --------------------------------------------------------------------------- #
# Frame decoding helpers
# --------------------------------------------------------------------------- #
def decode_image(payload: bytes) -> np.ndarray:
    """Decode JPEG/PNG bytes into a BGR numpy array.

    ``cv2.imdecode`` returns ``None`` for anything it cannot parse, so a bad
    upload surfaces as a clean ``ValueError`` instead of a segfault later.
    """
    if not payload:
        raise ValueError("Empty image payload")

    buffer = np.frombuffer(payload, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode image: unsupported or corrupt format")
    return frame


def encode_jpeg(frame: np.ndarray, quality: int | None = None) -> bytes:
    """Encode a BGR frame as JPEG bytes."""
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality or settings.JPEG_QUALITY)]
    ok, buffer = cv2.imencode(".jpg", frame, params)
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buffer.tobytes()
