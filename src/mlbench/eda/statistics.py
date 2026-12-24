"""Compute univariate aggregates from the same snapshot used for validation."""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import pandas as pd

from mlbench.data.loaders import DatasetStore
from mlbench.data.schemas import Column, DatasetSchema, get_schema
from mlbench.data.validation import ValidationReport, load_validated

from . import AnalysisError

LIMITATIONS = {
    "co2": (
        "Historical vehicle ratings cover a narrow cohort. Test cycles may differ "
        "from those used for newer vehicles.",
    ),
    "drug": (
        "The five-column release has no sodium-to-potassium measurement.",
        "Labels are for education only and cannot guide prescribing.",
    ),
    "cancer": (
        "Sample codes identify records and are excluded from predictor summaries.",
        "Ordinal codes describe ordered categories. Gaps need not be equal.",
        "These educational data cannot establish diagnostic performance.",
    ),
}

UNITS = {
    "ENGINESIZE": "L",
    "CYLINDERS": "cylinders",
    "FUELCONSUMPTION_CITY": "L/100 km",
    "FUELCONSUMPTION_HWY": "L/100 km",
    "FUELCONSUMPTION_COMB": "L/100 km",
    "FUELCONSUMPTION_COMB_MPG": "mpg",
    "CO2EMISSIONS": "g/km",
    "Age": "years",
}


@dataclass(frozen=True)
class NumericStats:
    count: int
    mean: float | None = None
    std: float | None = None
    minimum: float | None = None
    q1: float | None = None
    median: float | None = None
    q3: float | None = None
    maximum: float | None = None


@dataclass(frozen=True)
class Histogram:
    edges: list[float]
    counts: list[int]


@dataclass(frozen=True)
class ColumnSummary:
    role: Literal["predictor", "identifier", "target"]
    kind: str
    missing_count: int
    missing_percent: float
    unit: str | None = None
    numeric: NumericStats | None = None
    cardinality: int | None = None
    frequencies: dict[str, int] | None = None
    histogram: Histogram | None = None


@dataclass(frozen=True)
class Summary:
    sha256: str
    size_bytes: int
    task: str
    validation: ValidationReport
    columns: dict[str, ColumnSummary]
    limitations: tuple[str, ...]

    def to_json(self) -> str:
        """Extend the C04 report with aggregate-only fields and verified identity."""
        payload = {
            **self.validation.as_dict(),
            "report_version": "1.0",
            "input": {"sha256": self.sha256, "size_bytes": self.size_bytes},
            "task": self.task,
            "columns": {k: asdict(v) for k, v in self.columns.items()},
            "limitations": self.limitations,
        }
        return json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"


def describe_numeric(values: list[float]) -> NumericStats:
    """Use sample deviation and linear quartiles on observed numeric values."""
    n = len(values)
    if not n:
        return NumericStats(0)
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        raise AnalysisError("Numeric observations must be finite.")
    try:
        with np.errstate(over="raise", invalid="raise"):
            low, q1, median, q3, high = np.percentile(
                array, [0, 25, 50, 75, 100], method="linear"
            ).tolist()
            mean = float(array.mean())
            std = float(array.std(ddof=1)) if n > 1 else None
    except FloatingPointError as exc:
        raise AnalysisError("Numeric summary exceeds the supported range.") from exc
    return NumericStats(n, mean, std, low, q1, median, q3, high)


def _histogram(values: list[float]) -> Histogram:
    # A single bin keeps constant and one-row inputs legible.
    bins = 1 if min(values) == max(values) else 12
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        counts, edges = np.histogram(values, bins=bins)
    if not np.isfinite(edges).all() or not (np.diff(edges) > 0).all():
        raise AnalysisError("Histogram exceeds the supported precision.")
    return Histogram(edges.tolist(), counts.tolist())


def _column(
    rule: Column, schema: DatasetSchema, series: pd.Series, missing: int
) -> ColumnSummary:
    percent = 100 * missing / len(series)
    if rule == schema.identifier:
        return ColumnSummary("identifier", rule.kind, missing, percent)
    role: Literal["target", "predictor"] = (
        "target" if rule == schema.target else "predictor"
    )
    if rule.kind == "text":
        return ColumnSummary(
            role, rule.kind, missing, percent, cardinality=series.nunique()
        )
    if rule.choices:
        counts = Counter(map(str, series))
        return ColumnSummary(
            role,
            rule.kind,
            missing,
            percent,
            cardinality=len(counts),
            frequencies={choice: counts[choice] for choice in rule.choices},
        )

    ordinal = schema.dataset_id == "cancer"
    # Validation has already rejected unexpected missing tokens. Work on a copy.
    observed = [v for v in series if v != rule.missing_marker]
    values = [float(v) for v in observed]
    numeric = describe_numeric(values)
    frequencies = None
    histogram = None
    if ordinal or rule.name == "CYLINDERS":
        integers = Counter(int(v) for v in observed)
        levels = range(1, 11) if ordinal else sorted(integers)
        frequencies = {str(k): integers[k] for k in levels}
    elif rule.name != "MODELYEAR":
        histogram = _histogram(values)
    return ColumnSummary(
        role,
        "ordinal" if ordinal else rule.kind,
        missing,
        percent,
        unit=UNITS.get(rule.name),
        numeric=numeric,
        frequencies=frequencies,
        histogram=histogram,
    )


def summarize(store: DatasetStore, dataset_id: str) -> Summary:
    """Require C03 verification and C04 semantic acceptance before aggregation."""
    frame, report = load_validated(store, dataset_id)
    if report.errors:
        raise AnalysisError(
            "Semantic validation failed. Run data validate for details."
        )
    entry = store.manifest.select(dataset_id)
    schema = get_schema(dataset_id)
    try:
        columns = {
            c.name: _column(c, schema, frame[c.name], report.missing_counts[c.name])
            for c in schema.columns
        }
    except (ArithmeticError, ValueError) as exc:
        raise AnalysisError("Numeric data exceed the supported precision.") from exc
    return Summary(
        entry.sha256,
        entry.size_bytes,
        entry.task,
        report,
        columns,
        LIMITATIONS[dataset_id],
    )
