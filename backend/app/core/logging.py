"""Logging configuration.

A single ``configure_logging()`` call at startup wires up the root logger plus
uvicorn's loggers so everything shares one format.
"""

from __future__ import annotations

import logging
import sys
from logging.config import dictConfig

from app.core.config import settings

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-28s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging() -> None:
    """Install a consistent logging setup for the app and uvicorn."""
    dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "standard": {"format": _LOG_FORMAT, "datefmt": _DATE_FORMAT},
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "standard",
                    "stream": sys.stdout,
                },
            },
            "root": {"handlers": ["console"], "level": settings.LOG_LEVEL},
            "loggers": {
                "uvicorn": {"level": settings.LOG_LEVEL, "propagate": True, "handlers": []},
                "uvicorn.error": {"level": settings.LOG_LEVEL, "propagate": True, "handlers": []},
                "uvicorn.access": {"level": "WARNING", "propagate": True, "handlers": []},
                # Ultralytics is chatty at INFO (it prints a line per inference).
                "ultralytics": {"level": "WARNING", "propagate": True, "handlers": []},
            },
        }
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
