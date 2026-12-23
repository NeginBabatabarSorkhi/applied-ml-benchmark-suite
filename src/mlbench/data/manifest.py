"""Validated, versioned dataset identities from the configured data directory."""

import json
from pathlib import Path, PureWindowsPath
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    ValidationError,
    model_validator,
)

from . import DatasetError
from ._storage import directory

Text = Annotated[str, Field(min_length=1)]
Filename = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_().-]*\.csv$")]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Dataset(_Record):
    id: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]*$")]
    name: Text
    task: Literal["regression", "multiclass_classification", "binary_classification"]
    original_filename: Filename
    canonical_filename: Filename
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    size_bytes: Annotated[int, Field(gt=0)]
    expected_rows: Annotated[int, Field(gt=0)]
    expected_columns: Annotated[int, Field(gt=0)]
    columns: tuple[Text, ...]
    target: Text
    source_url: HttpUrl | None
    source_attribution: Text | None
    provenance_status: Literal["verified", "probable", "unverified"]
    license_status: Literal["identified", "unverified"]
    redistribution_status: Literal["permitted", "prohibited", "unverified"]
    limitations: tuple[Text, ...]

    @model_validator(mode="after")
    def check_identity(self) -> Self:
        if any(
            PureWindowsPath(n).is_reserved()
            for n in (self.canonical_filename, self.original_filename)
        ):
            raise ValueError("Reserved local filename.")
        if (
            len(set(self.columns)) != self.expected_columns
            or len(self.columns) != self.expected_columns
        ):
            raise ValueError(
                "Column names must be distinct and match the column count."
            )
        if self.target not in self.columns:
            raise ValueError("Target column missing from manifest headers.")
        return self


class Manifest(_Record):
    version: Annotated[int, Field(ge=1, le=1)]
    datasets: Annotated[tuple[Dataset, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def unique_entries(self) -> Self:
        if len({d.id for d in self.datasets}) != len(self.datasets):
            raise ValueError("Duplicate dataset identifier.")
        if len({d.canonical_filename.lower() for d in self.datasets}) != len(
            self.datasets
        ):
            raise ValueError("Duplicate canonical filename.")
        return self

    def select(self, identifier: str) -> Dataset:
        for dataset in self.datasets:
            if dataset.id == identifier:
                return dataset
        raise DatasetError("Unknown dataset identifier. Use 'mlbench data list'.")


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise DatasetError("Invalid dataset manifest: duplicate JSON member.")
        result[key] = value
    return result


def load_manifest(data_dir: Path) -> Manifest:
    try:
        with directory(data_dir) as root:
            content = root.read("manifest.json")
        json.loads(content.decode("utf-8"), object_pairs_hook=_unique_keys)
        return Manifest.model_validate_json(content)
    except ValidationError as exc:
        error = exc.errors(include_input=False, include_url=False)[0]
        raise DatasetError(f"Invalid dataset manifest: {error['msg']}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise DatasetError("Invalid dataset manifest: expected UTF-8 JSON.") from exc
    except FileNotFoundError as exc:
        raise DatasetError(
            "Dataset manifest missing. Place manifest.json in the configured data directory."
        ) from exc
    except OSError as exc:
        raise DatasetError("Cannot safely open dataset manifest.") from exc
