"""Inspect emitted diagnostics independently of the root logger."""

import json
import logging
from datetime import datetime, timedelta

import pytest

from mlbench.config import LoggingConfig
from mlbench.logging import configure_logging


@pytest.fixture(autouse=True)
def isolate_logger():
    logger = logging.getLogger("mlbench")
    handlers, level, propagate = logger.handlers[:], logger.level, logger.propagate
    logger.handlers.clear()
    yield
    logger.handlers[:] = handlers
    logger.setLevel(level)
    logger.propagate = propagate


def test_text_and_filter(capsys):
    configure_logging(LoggingConfig(level="WARNING", format="text"))
    logger = logging.getLogger("mlbench.example")
    logger.info("filtered")
    logger.warning("ready", extra={"attempt": 2})
    out, err = capsys.readouterr()
    stamp, text = err.strip().split(" ", 1)
    assert out == ""
    assert text == "WARNING mlbench.example: ready attempt=2"
    assert stamp.endswith("Z") and datetime.fromisoformat(
        stamp
    ).utcoffset() == timedelta(0)


def test_json_and_reconfiguration(capsys):
    root_handlers = logging.getLogger().handlers[:]
    logger = configure_logging(LoggingConfig(level="ERROR", format="text"))
    configure_logging(LoggingConfig(level="DEBUG", format="json"))
    logger.debug("ready", extra={"elapsed_ms": 3, "attempt": False, "token": "private"})
    out, err = capsys.readouterr()
    assert out == "" and len(err.splitlines()) == 1
    event = json.loads(err)
    timestamp = event.pop("timestamp")
    assert timestamp.endswith("Z") and datetime.fromisoformat(
        timestamp
    ).utcoffset() == timedelta(0)
    assert event == {
        "logger": "mlbench",
        "level": "DEBUG",
        "message": "ready",
        "elapsed_ms": 3,
    }
    assert logging.getLogger().handlers == root_handlers


@pytest.mark.parametrize("fmt", ["json", "text"])
def test_exception_details(fmt, capsys):
    logger = configure_logging(LoggingConfig(level="INFO", format=fmt))
    try:
        raise ValueError("private dataset contents")
    except ValueError:
        logger.exception("Configuration operation failed")
    line = capsys.readouterr().err
    assert "private dataset contents" not in line and "Traceback" not in line
    if fmt == "json":
        assert json.loads(line)["exception_type"] == "ValueError"
    else:
        assert "exception_type=ValueError" in line
