# =============================================================================
# YOLO Vision Dashboard — backend image
#
# Multi-stage build:
#   Stage 1 (builder) installs Python dependencies into a virtualenv.
#   Stage 2 (runtime)  copies that venv into a slim image with no build tools.
#
# This keeps the final image far smaller and gives it a smaller attack surface,
# because compilers and headers never ship to production.
# =============================================================================

# -----------------------------------------------------------------------------
# Stage 1: build dependencies
# -----------------------------------------------------------------------------
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# `build-essential` is needed by a few packages that compile on install.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# IMPORTANT: install the CPU-only PyTorch build first.
# The default PyPI wheel bundles the full CUDA runtime (~2.5 GB). The CPU wheel
# is ~200 MB and is all this project needs, since it targets webcam-rate
# inference on a nano model. Installing it up front means the `ultralytics`
# dependency below is already satisfied and will not pull the CUDA wheel.
# For a GPU image, delete this line and use an `nvidia/cuda` base instead.
RUN pip install --no-cache-dir \
        torch==2.13.0 torchvision==0.28.0 \
        --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# -----------------------------------------------------------------------------
# Stage 2: runtime
# -----------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

# Runtime shared libraries OpenCV links against.
# We use opencv-python-*headless*, so no GUI/X11 libraries are required —
# only glib. Installing the full opencv-python here would drag in ~100 MB of
# desktop libraries that a server can never use.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Run as an unprivileged user: a container process should never be root.
RUN useradd --create-home --shell /bin/bash --uid 1000 appuser

COPY --from=builder /opt/venv /opt/venv

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # Ultralytics writes settings and fonts here; must be writable by appuser.
    YOLO_CONFIG_DIR=/home/appuser/.config/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

COPY --chown=appuser:appuser app ./app

# Pre-download the weights at build time. Without this the first container
# start would block on a ~6 MB GitHub download, and the image would not work
# at all in an air-gapped environment.
ARG MODEL_NAME=yolov8n.pt
ENV MODEL_NAME=${MODEL_NAME} \
    MODEL_DIR=/app/models

RUN mkdir -p /app/models /app/data /home/appuser/.config/Ultralytics \
    && python -c "\
from ultralytics import YOLO; \
import shutil, pathlib; \
YOLO('${MODEL_NAME}'); \
src = pathlib.Path('${MODEL_NAME}'); \
dst = pathlib.Path('/app/models/${MODEL_NAME}'); \
shutil.copy(src, dst) if src.exists() and not dst.exists() else None; \
print('cached', dst)" \
    && chown -R appuser:appuser /app /home/appuser

USER appuser

ENV HOST=0.0.0.0 \
    PORT=8000 \
    DATABASE_URL=sqlite+aiosqlite:////app/data/detections.db

EXPOSE 8000

# The model takes a few seconds to load, so allow a generous start period
# before failed probes start counting against the container.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://localhost:8000/api/health || exit 1

# One worker: the model is held in memory and each worker would load its own
# copy. Scale with more containers behind a load balancer rather than more
# workers, and note that in-memory session state is per-process.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
