"""Application configuration.

All settings are read from environment variables (or a local ``.env`` file) so the
same image can run in dev, test and production without code changes.
See ``backend/.env.example`` for the full list.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent


class Settings(BaseSettings):
    """Runtime configuration for the YOLO Vision Dashboard backend."""

    model_config = SettingsConfigDict(
        env_file=BACKEND_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # ``model_`` is a protected prefix in pydantic v2; we opt out so that
        # ``MODEL_NAME`` / ``MODEL_DIR`` keep their natural names.
        protected_namespaces=(),
    )

    # ---------------------------------------------------------------- app ---
    APP_NAME: str = "YOLO Vision Dashboard"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # CORS: the Vite dev server runs on 5173, the nginx production image on 80.
    CORS_ORIGINS: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://localhost",
        ]
    )

    # -------------------------------------------------------------- model ---
    # Any Ultralytics checkpoint name or a path to a local .pt file.
    # Nano models ("n" suffix) are the lightweight ones -- they run in real time
    # on a plain CPU, which is what this project targets.
    MODEL_NAME: str = "yolov8n.pt"
    MODEL_DIR: Path = BACKEND_ROOT / "models"

    # "cpu", "cuda", "cuda:0", "mps" ... or "auto" to pick the best available.
    DEVICE: str = "auto"

    # Inference input resolution. YOLO letterboxes every frame to a square of
    # this size. Smaller = faster and less accurate. Must be a multiple of 32.
    IMAGE_SIZE: int = 640

    # Default thresholds; the frontend can override them per request.
    CONFIDENCE_THRESHOLD: float = 0.35
    IOU_THRESHOLD: float = 0.45
    MAX_DETECTIONS: int = 100

    # Use half precision (FP16) on CUDA. Ignored on CPU, which has no FP16 path.
    HALF_PRECISION: bool = False

    # Warm the model with a dummy frame at startup so the first real request is
    # not 10x slower than the rest (lazy CUDA/cuDNN init, memory allocation...).
    WARMUP_ON_STARTUP: bool = True

    # Number of worker threads used for inference. PyTorch releases the GIL
    # during the forward pass, so threads give real parallelism here.
    INFERENCE_WORKERS: int = 2

    # ------------------------------------------------------------- output ---
    # JPEG quality for the annotated frame we send back (1-100).
    JPEG_QUALITY: int = 80

    # ----------------------------------------------------------- database ---
    DATABASE_URL: str = f"sqlite+aiosqlite:///{PROJECT_ROOT / 'data' / 'detections.db'}"

    # Detections are written by a background task in batches; per-frame writes
    # would stall the inference loop.
    DB_WRITE_BATCH_SIZE: int = 50
    DB_WRITE_INTERVAL_SECONDS: float = 2.0
    DB_QUEUE_MAX_SIZE: int = 10_000
    # Only persist detections at or above this confidence (keeps the DB useful).
    DB_MIN_CONFIDENCE: float = 0.50

    # ----------------------------------------------------------- counting ---
    # Classes tracked by the virtual counting line, as COCO class names.
    COUNTING_CLASSES: list[str] = Field(
        default_factory=lambda: ["person", "car", "motorcycle"]
    )

    # Tracker tuning (see app/services/tracker.py).
    TRACK_MAX_AGE: int = 30          # frames a lost track survives
    TRACK_MIN_HITS: int = 2          # detections before a track is "confirmed"
    TRACK_IOU_THRESHOLD: float = 0.25
    # Fallback association distance for fast objects whose boxes no longer
    # overlap between frames, measured in box-diagonals. 1.0 = "the centre may
    # move up to one object-length per frame and still be the same object".
    TRACK_MAX_CENTER_DISTANCE: float = 1.0

    # ---------------------------------------------------------- sessions ---
    SESSION_TTL_SECONDS: float = 300.0     # drop idle sessions after 5 min
    SESSION_SWEEP_INTERVAL_SECONDS: float = 60.0
    MAX_SESSIONS: int = 32

    # ------------------------------------------------------------ limits ---
    MAX_FRAME_BYTES: int = 8 * 1024 * 1024  # reject frames larger than 8 MB

    @field_validator("CORS_ORIGINS", "COUNTING_CLASSES", mode="before")
    @classmethod
    def _split_csv(cls, value: object) -> object:
        """Allow ``A,B,C`` in addition to a JSON list in the environment."""
        if isinstance(value, str) and not value.strip().startswith("["):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("IMAGE_SIZE")
    @classmethod
    def _multiple_of_32(cls, value: int) -> int:
        if value % 32 != 0:
            raise ValueError("IMAGE_SIZE must be a multiple of 32 (YOLO stride)")
        return value

    @property
    def model_path(self) -> Path:
        """Absolute path of the checkpoint, inside ``MODEL_DIR`` if not absolute."""
        candidate = Path(self.MODEL_NAME)
        if candidate.is_absolute():
            return candidate
        return self.MODEL_DIR / candidate


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached accessor so settings are parsed exactly once per process."""
    return Settings()


settings = get_settings()
