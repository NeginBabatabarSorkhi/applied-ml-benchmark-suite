"""Verify the installed package contract."""

import subprocess
import sys
from importlib import metadata
from pathlib import Path

import mlbench


def test_distribution_identity() -> None:
    distribution = metadata.distribution("applied-ml-benchmark-suite")
    assert distribution.metadata["Name"] == "applied-ml-benchmark-suite"
    assert distribution.version == "0.1.0"
    assert mlbench.__version__ == distribution.version


def test_isolated_import(tmp_path: Path) -> None:
    """Import from an empty directory with network and dataset reads guarded."""
    probe = """
import sys

def guard(event, args):
    if event.startswith("socket."):
        raise RuntimeError("Package import attempted network access")
    if event == "open" and str(args[0]).lower().endswith((".csv", ".parquet")):
        raise RuntimeError("Package import attempted to open a dataset")

sys.addaudithook(guard)
import mlbench
print(mlbench.__version__)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == mlbench.__version__
    assert list(tmp_path.iterdir()) == []
