"""Structured execution logging for console, file, and UI consumption."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def get_logger(name: str = "research_agent") -> logging.Logger:
    """Return a configured standard Python logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


class ExecutionLogger:
    """Collects structured execution events and persists run logs."""

    def __init__(
        self,
        run_id: str | None = None,
        outputs_dir: Path | None = None,
        run_timestamp: datetime | None = None,
    ) -> None:
        self.run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        timestamp = run_timestamp or datetime.now(timezone.utc)
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("Run timestamps must be timezone-aware.")
        self.run_timestamp = timestamp.astimezone(timezone.utc).isoformat()
        self.outputs_dir = outputs_dir
        self.events: list[dict[str, Any]] = []
        self._logger = get_logger(f"research_agent.{self.run_id}")

    def log(self, stage: str, message: str, level: str = "INFO", details: dict[str, Any] | None = None) -> dict[str, Any]:
        """Record an event in memory and emit it to the Python logger."""
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_timestamp": self.run_timestamp,
            "run_id": self.run_id,
            "stage": stage,
            "level": level,
            "message": message,
            "details": details or {},
        }
        self.events.append(event)
        log_fn = getattr(self._logger, level.lower(), self._logger.info)
        log_fn("[%s] %s", stage, message)
        return event

    def save(self, filename: str | None = None) -> Path | None:
        """Persist collected execution events to a JSON log file."""
        if self.outputs_dir is None:
            return None
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        path = self.outputs_dir / (filename or f"execution_log_{self.run_id}.json")
        path.write_text(json.dumps(self.events, indent=2, default=str), encoding="utf-8")
        return path
