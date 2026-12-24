"""Byte-preserving preparation and verified tabular loading."""

import csv
import hashlib
import io
from pathlib import Path

import pandas as pd

from mlbench.config import BenchmarkConfig

from . import DatasetError
from ._storage import directory
from .manifest import Dataset, Manifest, load_manifest


class DatasetMissingError(DatasetError):
    """The selected dataset has no prepared file."""


class DatasetIntegrityError(DatasetError):
    """The bytes differ from the manifest identity."""


def _check(content: bytes, entry: Dataset) -> None:
    if (
        len(content) != entry.size_bytes
        or hashlib.sha256(content).hexdigest() != entry.sha256
    ):
        raise DatasetIntegrityError(
            f"{entry.id}: file size or SHA-256 checksum mismatch."
        )


class DatasetStore:
    def __init__(self, config: BenchmarkConfig):
        self.data_dir = config.paths.data_dir
        self.manifest: Manifest = load_manifest(self.data_dir)

    def prepare(self, identifier: str, source: Path) -> None:
        entry = self.manifest.select(identifier)
        try:
            if not source.is_file():
                raise DatasetError("Source must be an existing regular file.")
            with source.open("rb") as stream:
                content = stream.read(entry.size_bytes + 1)
            _check(content, entry)
            with directory(self.data_dir, raw=True, create=True) as raw:
                raw.publish(entry.canonical_filename, content)
        except OSError as exc:
            raise DatasetError(
                f"{entry.id}: cannot safely read source or publish destination."
            ) from exc

    def load(self, identifier: str) -> pd.DataFrame:
        entry = self.manifest.select(identifier)
        try:
            with directory(self.data_dir, raw=True) as raw:
                content = raw.read(entry.canonical_filename, entry.size_bytes)
        except FileNotFoundError as exc:
            raise DatasetMissingError(
                f"{entry.id}: prepared file missing. Run 'mlbench data prepare'."
            ) from exc
        except OSError as exc:
            raise DatasetError(f"{entry.id}: cannot safely open dataset.") from exc
        _check(content, entry)
        try:
            text = content.decode("utf-8")
            records = csv.reader(io.StringIO(text, newline=""), strict=True)
            header = next(records, [])
            if entry.target not in header:
                raise DatasetError(f"{entry.id}: missing target column.")
            if tuple(header) != entry.columns:
                raise DatasetError(
                    f"{entry.id}: unexpected ordered headers or column count."
                )
            for record in records:
                if len(record) != entry.expected_columns:
                    raise DatasetError(f"{entry.id}: malformed CSV record width.")
            frame = pd.read_csv(
                io.StringIO(text, newline=""),
                engine="python",
                dtype=str,
                na_filter=False,
                keep_default_na=False,
                skip_blank_lines=False,
            )
        except UnicodeDecodeError as exc:
            raise DatasetError(f"{entry.id}: invalid UTF-8.") from exc
        except (csv.Error, pd.errors.ParserError) as exc:
            raise DatasetError(f"{entry.id}: malformed CSV.") from exc
        if frame.shape != (entry.expected_rows, entry.expected_columns):
            raise DatasetError(f"{entry.id}: unexpected row or column count.")
        return frame
