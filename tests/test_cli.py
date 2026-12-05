"""Exercise the installed command in isolated subprocesses."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from mlbench import __version__

DEFAULT = Path(__file__).resolve().parents[1] / "configs/default.yaml"


def invoke(cwd, *args):
    return subprocess.run(
        [sys.executable, "-m", "mlbench", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("args", [("--help",), ("config", "--help"), ()])
def test_help(tmp_path, args):
    p = invoke(tmp_path, *args)
    assert p.returncode == 0 and "config" in p.stdout.lower()


def test_version(tmp_path):
    p = invoke(tmp_path, "--version")
    assert (p.returncode, p.stdout.strip(), p.stderr) == (0, __version__, "")


def test_valid_commands(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_bytes(DEFAULT.read_bytes())
    args = ["--config", path.name]
    p = invoke(tmp_path, "config", "validate", *args)
    assert (p.returncode, p.stdout.strip(), p.stderr) == (
        0,
        "Configuration is valid.",
        "",
    )
    a = invoke(tmp_path, "config", "show", *args)
    b = invoke(tmp_path, "config", "show", *args)
    assert a.returncode == b.returncode == 0
    assert a.stdout == b.stdout and a.stderr == ""
    assert json.loads(a.stdout)["paths"]["data_dir"] == str(tmp_path.parent / "data")


@pytest.mark.parametrize("command", ["show", "validate"])
@pytest.mark.parametrize("content", [None, "invalid: true", "random_seed: ["])
def test_invalid_config(tmp_path, command, content):
    if content is not None:
        (tmp_path / "bad.yaml").write_text(content)
    p = invoke(tmp_path, "config", command, "--config", "bad.yaml")
    assert p.returncode == 2 and p.stdout == ""
    assert "Error:" in p.stderr and "Traceback" not in p.stderr


def test_import_does_not_initialize_cli(tmp_path):
    probe = """
import logging
import sys

def guard(event, args):
    if event == "open" and str(args[0]).lower().endswith((".yaml", ".yml")):
        raise RuntimeError("Import attempted to read configuration")

sys.addaudithook(guard)
logger = logging.getLogger("mlbench")
before = (logger.handlers[:], logger.level, logger.propagate)
import mlbench.__main__
assert before == (logger.handlers, logger.level, logger.propagate)
"""
    p = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert (p.returncode, p.stdout, p.stderr) == (0, "", "")
    assert not list(tmp_path.iterdir())
