"""Publish complete, local, aggregate-only reports per dataset."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from mlbench.data.loaders import DatasetStore
from mlbench.data.schemas import get_schema

from . import AnalysisError
from .plots import FIGURES, TITLES, plot_summary
from .statistics import Summary, summarize


def _format(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}".rstrip("0").rstrip(".")


def markdown(summary: Summary) -> str:
    """Render the aggregate report using only the fields allowed in JSON."""
    v = summary.validation
    lines = [
        f"# {TITLES[v.dataset_id]} · Descriptive overview",
        "",
        f"**{v.row_count:,} rows** · **{v.column_count} fields** · "
        f"{summary.task.replace('_', ' ')} · {v.status.replace('_', ' ')}",
        "",
        f"Dataset `{v.dataset_id}` · schema {v.schema_version} · {summary.size_bytes:,} bytes",
        "",
        f"Verified SHA-256 `{summary.sha256}`",
        "",
        "These full-file summaries describe the observed sample before splitting. "
        "Decisions on features, transformations and models require development data "
        "after the evaluation split is frozen.",
        "",
        "## Scope",
        "",
        *(f"- {note}" for note in summary.limitations),
    ]
    if v.dataset_id == "co2":
        years = summary.columns["MODELYEAR"].numeric
        emissions = summary.columns["CO2EMISSIONS"].numeric
        assert years and emissions
        if "MODELYEAR" in v.constant_columns:
            lines.extend(["", f"All ratings come from model year {years.minimum:.0f}."])
        lines.extend(
            [
                "",
                f"Median CO₂ emissions were **{_format(emissions.median)} g/km**. "
                f"The middle half fell between {_format(emissions.q1)} and "
                f"{_format(emissions.q3)} g/km.",
            ]
        )
    if v.target_distribution:
        shares = [count / v.row_count for count in v.target_distribution.values()]
        lines.extend(
            [
                "",
                f"Class shares range from **{min(shares):.2%}** to **{max(shares):.2%}**.",
            ]
        )
        lines.extend(
            [
                "",
                "## Class balance",
                "",
                "| Label | Rows | Share |",
                "| --- | ---: | ---: |",
            ]
        )
        for label, count in v.target_distribution.items():
            lines.append(f"| {label} | {count:,} | {count / v.row_count:.2%} |")
    lines.extend(
        [
            "",
            "## Field inventory",
            "",
            "| Field | Role | Type | Missing | Missing share | Distinct categories |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for name, col in summary.columns.items():
        distinct = "—" if col.cardinality is None else str(col.cardinality)
        lines.append(
            f"| {name} | {col.role} | {col.kind.replace('_', ' ')} | "
            f"{col.missing_count} | {col.missing_percent:.2f}% | {distinct} |"
        )
    lines.extend(
        [
            "",
            "## Numeric summaries",
            "",
            "Observed values only. SD uses n − 1. Quartiles use linear interpolation. "
            "An em dash marks an undefined statistic.",
            "",
            "| Field | n | Mean | SD | Min | Q1 | Median | Q3 | Max |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, col in summary.columns.items():
        stats = col.numeric
        if stats:
            unit = f" ({col.unit})" if col.unit else ""
            values = [
                stats.mean,
                stats.std,
                stats.minimum,
                stats.q1,
                stats.median,
                stats.q3,
                stats.maximum,
            ]
            lines.append(
                f"| {name}{unit} | {stats.count} | "
                + " | ".join(map(_format, values))
                + " |"
            )
    lines.extend(
        [
            "",
            "![Marginal distributions](figures/distributions.png)",
            "",
            "## Category counts",
            "",
            "Counts cover each field separately. Open text appears only as cardinality.",
            "",
            "![Category frequencies](figures/categories.png)",
            "",
            "## Quality assessment",
            "",
            f"Full rows beyond the first copy **{v.exact_duplicate_rows}**. "
            f"Repeated predictor groups **{v.duplicate_profile_groups}**. "
            f"Groups with conflicting targets **{v.conflicting_target_groups}**.",
            "",
            "Constant columns — " + (", ".join(v.constant_columns) or "none") + ".",
        ]
    )
    if v.identifiers:
        ids = v.identifiers
        lines.extend(
            [
                "",
                f"Among {ids.distinct} distinct identifiers, {ids.repeated_groups} repeat "
                f"and {ids.conflicting_target_groups} have conflicting labels. "
                f"There are {ids.excess_rows} occurrences beyond the first. "
                "BareNuc question marks count as missing. All rows remain in the file.",
            ]
        )
    lines.extend(
        [
            "",
            "![Quality counts](figures/quality.png)",
            "",
            "### Validation warnings",
            "",
        ]
    )
    for warning in v.warnings:
        field = f" · {warning.column}" if warning.column else ""
        lines.append(f"- `{warning.code}`{field} · {warning.count} — {warning.message}")
    if not v.warnings:
        lines.append("No warnings.")
    return "\n".join(lines) + "\n"


def _owned(path: Path, identifier: str) -> bool:
    """Refuse to replace an unknown tree or follow links in managed output."""
    if path.is_symlink() or not path.is_dir():
        return False
    figures = path / "figures"
    children = list(path.iterdir())
    if {p.name for p in children} != {"figures", "summary.json", "report.md"}:
        return False
    if any(p.is_symlink() or (p != figures and not p.is_file()) for p in children):
        return False
    if not figures.is_dir() or {p.name for p in figures.iterdir()} != set(FIGURES):
        return False
    if any(p.is_symlink() or not p.is_file() for p in figures.iterdir()):
        return False
    try:
        record = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    except ValueError:
        return False
    return (
        isinstance(record, dict)
        and record.get("dataset_id") == identifier
        and record.get("report_version") == "1.0"
    )


def generate_report(store: DatasetStore, dataset_id: str, artifact_dir: Path) -> Path:
    """Retire the previous result, then publish a complete staged directory."""
    get_schema(dataset_id)
    root = artifact_dir / "eda"
    if root.is_symlink() or root.resolve().is_relative_to(store.data_dir.resolve()):
        raise AnalysisError("Choose a separate, local EDA directory.")
    destination = root / dataset_id
    previous = root / f".previous-{dataset_id}"
    for path in (destination, previous):
        if path.is_symlink() or (path.exists() and not _owned(path, dataset_id)):
            raise AnalysisError("Output contains unmanaged files or links.")
    if destination.exists():
        if previous.exists():
            raise AnalysisError("Check existing report versions before retrying.")
        destination.rename(previous)
    summary = summarize(store, dataset_id)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=f".{dataset_id}-") as temp:
        stage = Path(temp) / "new"
        stage.mkdir()
        (stage / "summary.json").write_text(
            summary.to_json(), encoding="utf-8", newline="\n"
        )
        (stage / "report.md").write_text(
            markdown(summary), encoding="utf-8", newline="\n"
        )
        plot_summary(summary, stage / "figures")
        stage.rename(destination)
        if previous.exists():
            previous.rename(Path(temp) / "retired")
    return destination
