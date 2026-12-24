"""Non-mutating, aggregate-only checks on tables returned by C03 ingestion."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from numbers import Integral, Real
from typing import Literal

import pandas as pd

from . import DatasetError
from .loaders import DatasetIntegrityError, DatasetMissingError, DatasetStore
from .schemas import Column, DatasetSchema, get_schema


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    count: int
    message: str
    column: str | None = None


@dataclass(frozen=True)
class GroupStats:
    distinct: int
    repeated_groups: int
    excess_rows: int
    conflicting_target_groups: int


@dataclass
class ValidationReport:
    dataset_id: str
    schema_version: str
    row_count: int
    column_count: int
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)
    missing_counts: dict[str, int] = field(default_factory=dict)
    invalid_type_counts: dict[str, int] = field(default_factory=dict)
    invalid_domain_counts: dict[str, int] = field(default_factory=dict)
    exact_duplicate_rows: int | None = None
    duplicate_profile_groups: int | None = None
    conflicting_target_groups: int | None = None
    constant_columns: list[str] = field(default_factory=list)
    target_distribution: dict[str, int] | None = None
    identifiers: GroupStats | None = None

    @property
    def status(self) -> Literal["failed", "passed_with_warnings", "passed"]:
        if self.errors:
            return "failed"
        return "passed_with_warnings" if self.warnings else "passed"

    def as_dict(self) -> dict[str, object]:
        return {"status": self.status, **asdict(self)}

    def to_json(self) -> str:
        return json.dumps(self.as_dict(), sort_keys=True, indent=2, allow_nan=False)


@dataclass(frozen=True)
class UnavailableDataset:
    """A batch entry for which no semantic measurements could be made."""

    dataset_id: str
    code: str
    message: str
    status: Literal["unavailable"] = field(default="unavailable", init=False)

    def as_dict(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "status": self.status,
            "errors": [{"code": self.code, "message": self.message}],
        }


_INTEGER = re.compile(r"[+-]?[0-9]+")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
CellState = Literal["valid", "marker", "missing", "type", "domain", "outside_range"]


def _check_cell(rule: Column, value: object) -> CellState:
    if not pd.api.types.is_scalar(value):
        return "type"
    if pd.isna(value):
        return "missing"
    token = str(value)
    if token == rule.missing_marker:
        return "marker"
    if not token.strip() or token == "?":
        return "missing"
    if rule.kind == "text":
        if not isinstance(value, str):
            return "type"
        return "valid" if token == token.strip() and token.isprintable() else "domain"
    if rule.kind in ("category", "class_code"):
        if not isinstance(value, str) and not (
            rule.kind == "class_code" and isinstance(value, Integral)
        ):
            return "type"
        return "valid" if token in rule.choices else "domain"
    if isinstance(value, bool) or not isinstance(value, (str, Real)):
        return "type"
    if rule.kind == "identifier":
        return "valid" if token.isascii() and token.isdigit() else "type"
    if rule.kind == "positive_number":
        if not _NUMBER.fullmatch(token):
            return "type"
        number = float(token)
        return "valid" if math.isfinite(number) and number > 0 else "domain"
    if not _INTEGER.fullmatch(token):
        return "type"
    try:
        integer = int(token)
    except ValueError:
        return "type"
    if rule.minimum is not None and integer < rule.minimum:
        return "domain"
    if rule.maximum is not None and integer > rule.maximum:
        return "domain"
    if rule.observed_range:
        low, high = rule.observed_range
        if not low <= integer <= high:
            return "outside_range"
    return "valid"


type ComparisonKey = int | Decimal | str


def _comparison_key(rule: Column, value: object) -> ComparisonKey:
    """Compare valid numeric tokens exactly, retaining all other spellings."""
    token = str(value)
    if rule.kind == "integer":
        return int(token)
    if rule.kind == "positive_number":
        return Decimal(token)
    return token


def _inspect_column(
    rule: Column, values: list[object], report: ValidationReport
) -> list[ComparisonKey | None]:
    counts: Counter[CellState] = Counter()
    tokens: list[ComparisonKey | None] = []
    observed: set[ComparisonKey] = set()
    for value in values:
        state = _check_cell(rule, value)
        counts[state] += 1
        if state in ("valid", "outside_range"):
            key = _comparison_key(rule, value)
            observed.add(key)
            tokens.append(key)
        elif state == "marker":
            tokens.append(rule.missing_marker)
        else:
            tokens.append(None)

    name = rule.name
    report.missing_counts[name] = counts["missing"] + counts["marker"]
    report.invalid_type_counts[name] = counts["type"]
    report.invalid_domain_counts[name] = counts["domain"]
    for count, code, message in (
        (counts["missing"], "MISSING_REQUIRED", "Required value is missing."),
        (
            counts["type"],
            "INVALID_TYPE",
            f"Expected {rule.kind.replace('_', ' ')} values.",
        ),
        (counts["domain"], "INVALID_DOMAIN", "Value violates the column domain."),
    ):
        if count:
            report.errors.append(ValidationIssue(code, count, message, name))
    if counts["marker"]:
        report.warnings.append(
            ValidationIssue(
                "MISSING_MARKER",
                counts["marker"],
                "Documented missing marker retained.",
                name,
            )
        )
    if counts["outside_range"]:
        report.warnings.append(
            ValidationIssue(
                "OUTSIDE_OBSERVED_RANGE",
                counts["outside_range"],
                "Outside the original observed range.",
                name,
            )
        )
    if len(observed) == 1:
        report.constant_columns.append(name)
        report.warnings.append(
            ValidationIssue(
                "CONSTANT_COLUMN", 1, "Only one distinct nonmissing valid value.", name
            )
        )
    return tokens


def _group_counts(
    keys: list[tuple[ComparisonKey | None, ...]], targets: list[ComparisonKey | None]
) -> GroupStats:
    sizes: Counter[tuple[ComparisonKey | None, ...]] = Counter()
    labels: dict[tuple[ComparisonKey | None, ...], set[ComparisonKey]] = defaultdict(
        set
    )
    for key, target in zip(keys, targets, strict=True):
        if None in key:
            continue
        sizes[key] += 1
        if target is not None:
            labels[key].add(target)
    return GroupStats(
        distinct=len(sizes),
        repeated_groups=sum(n > 1 for n in sizes.values()),
        excess_rows=sum(n - 1 for n in sizes.values()),
        conflicting_target_groups=sum(len(group) > 1 for group in labels.values()),
    )


def _inspect_groups(
    schema: DatasetSchema,
    columns: dict[str, list[ComparisonKey | None]],
    report: ValidationReport,
) -> None:
    targets = columns[schema.target.name]
    if schema.target.choices:
        counts = Counter(targets)
        report.target_distribution = {
            label: counts[label] for label in schema.target.choices
        }
    profiles = list(zip(*(columns[c.name] for c in schema.predictors), strict=True))
    groups = _group_counts(profiles, targets)
    report.duplicate_profile_groups = groups.repeated_groups
    report.conflicting_target_groups = groups.conflicting_target_groups
    if groups.repeated_groups:
        report.warnings.append(
            ValidationIssue(
                "DUPLICATE_PROFILE",
                groups.repeated_groups,
                "Predictor profiles occur more than once.",
            )
        )
    if groups.conflicting_target_groups:
        report.warnings.append(
            ValidationIssue(
                "CONFLICTING_TARGET",
                groups.conflicting_target_groups,
                "Identical predictor profiles have different targets.",
            )
        )
    if schema.identifier:
        name = schema.identifier.name
        ids = _group_counts([(value,) for value in columns[name]], targets)
        report.identifiers = ids
        if ids.repeated_groups:
            report.warnings.append(
                ValidationIssue(
                    "REPEATED_ID",
                    ids.repeated_groups,
                    "Sample identifiers occur more than once.",
                    name,
                )
            )
        if ids.conflicting_target_groups:
            report.warnings.append(
                ValidationIssue(
                    "CONFLICTING_ID_TARGET",
                    ids.conflicting_target_groups,
                    "Repeated identifiers have different targets.",
                    name,
                )
            )


def validate_frame(dataset_id: str, frame: pd.DataFrame) -> ValidationReport:
    """Check a frame without requiring a manifest-sized sample or changing its values."""
    schema = get_schema(dataset_id)
    report = ValidationReport(dataset_id, schema.version, *frame.shape)
    expected = [rule.name for rule in schema.columns]
    if frame.empty:
        report.errors.append(ValidationIssue("EMPTY_DATASET", 1, "The table is empty."))
    if not frame.columns.equals(pd.Index(expected)):
        report.errors.append(
            ValidationIssue(
                "INVALID_COLUMNS",
                1,
                "Expected all schema columns exactly once, in order.",
            )
        )
        return report
    columns = {
        rule.name: _inspect_column(rule, frame[rule.name].tolist(), report)
        for rule in schema.columns
    }
    # Exact duplicates include every original field, even the identifier.
    rows = (
        tuple((type(value), str(value)) for value in row)
        for row in frame.itertuples(index=False, name=None)
    )
    report.exact_duplicate_rows = len(frame) - len(set(rows))
    if report.exact_duplicate_rows:
        report.warnings.append(
            ValidationIssue(
                "DUPLICATE_ROW",
                report.exact_duplicate_rows,
                "Repeated full rows beyond their first occurrence.",
            )
        )
    _inspect_groups(schema, columns, report)
    return report


def load_validated(
    store: DatasetStore, dataset_id: str
) -> tuple[pd.DataFrame, ValidationReport]:
    """Return one verified snapshot and its report, including any semantic errors."""
    entry = store.manifest.select(dataset_id)
    schema = get_schema(dataset_id)
    if entry.target != schema.target.name or entry.task != schema.task:
        raise DatasetError(
            "Manifest task or target does not match the validation schema."
        )
    frame = store.load(dataset_id)
    return frame, validate_frame(dataset_id, frame)


def validate_dataset(store: DatasetStore, dataset_id: str) -> ValidationReport:
    """Enter through C03 verification before applying the matching semantic contract."""
    return load_validated(store, dataset_id)[1]


def validate_batch(store: DatasetStore) -> list[ValidationReport | UnavailableDataset]:
    """Collect one result per manifest entry, isolating expected input failures."""
    results: list[ValidationReport | UnavailableDataset] = []
    for entry in store.manifest.datasets:
        try:
            results.append(validate_dataset(store, entry.id))
        except DatasetMissingError:
            results.append(
                UnavailableDataset(
                    entry.id, "DATASET_MISSING", "The prepared file is missing."
                )
            )
        except DatasetIntegrityError:
            results.append(
                UnavailableDataset(
                    entry.id,
                    "INTEGRITY_MISMATCH",
                    "File size or SHA-256 differs from the manifest.",
                )
            )
        except DatasetError:
            # Paths, parser text and untrusted values must stay out of public reports.
            results.append(
                UnavailableDataset(
                    entry.id,
                    "DATASET_UNAVAILABLE",
                    "Unable to load the dataset or match its schema.",
                )
            )
    return results
