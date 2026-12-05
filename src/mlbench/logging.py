"""Explicit, application-scoped diagnostic logging."""

import json
import logging
from datetime import UTC, datetime
from threading import Lock

from mlbench.config import LoggingConfig

_lock = Lock()


class _DiagnosticFormatter(logging.Formatter):
    def __init__(self, settings: LoggingConfig) -> None:
        super().__init__()
        self.settings = settings

    def format(self, record: logging.LogRecord) -> str:
        timestamp = (
            datetime.fromtimestamp(record.created, UTC)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )
        fields: dict[str, str | int] = {
            "timestamp": timestamp,
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ("attempt", "elapsed_ms"):
            value = getattr(record, key, None)
            if type(value) is int and value >= 0:
                fields[key] = value
        if record.exc_info and record.exc_info[0]:
            fields["exception_type"] = record.exc_info[0].__name__
        if self.settings.format == "json":
            return json.dumps(fields, ensure_ascii=False)
        details = "".join(
            f" {k}={v}"
            for k, v in fields.items()
            if k in {"attempt", "elapsed_ms", "exception_type"}
        )
        return f"{timestamp} {record.levelname} {record.name}: {fields['message']}{details}"


def configure_logging(settings: LoggingConfig) -> logging.Logger:
    """Configure the mlbench hierarchy; leave the application's root logger alone."""
    logger = logging.getLogger("mlbench")
    with _lock:
        handler = next((h for h in logger.handlers if h.name == "mlbench.stderr"), None)
        if handler is None:
            handler = logging.StreamHandler()
            handler.name = "mlbench.stderr"
            logger.addHandler(handler)
        handler.setFormatter(_DiagnosticFormatter(settings))
        handler.setLevel(settings.level)
        logger.setLevel(settings.level)
        logger.propagate = False
    return logger
