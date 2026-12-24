"""Commands for configuration, local ingestion, and data quality."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

import typer

from mlbench import __version__
from mlbench.config import BenchmarkConfig, ConfigError, load_config
from mlbench.data import DatasetError
from mlbench.logging import configure_logging

if TYPE_CHECKING:
    from mlbench.data.loaders import DatasetStore
    from mlbench.data.validation import UnavailableDataset, ValidationReport

app = typer.Typer(
    help="Inspect settings, verify files, and validate benchmark datasets.",
    add_completion=False,
    pretty_exceptions_enable=False,
)
config_app = typer.Typer(help="Validate and display a YAML configuration.")
app.add_typer(config_app, name="config")
ConfigFile = Annotated[
    Path, typer.Option("--config", help="Path to a UTF-8 YAML file.")
]


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option(
            "--version", help="Print the installed version and exit.", is_eager=True
        ),
    ] = False,
) -> None:
    if version:
        typer.echo(__version__)
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())


def _read(path: Path) -> BenchmarkConfig:
    try:
        settings = load_config(path)
    except ConfigError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(2) from exc
    configure_logging(settings.logging)
    return settings


@config_app.command()
def validate(config: ConfigFile) -> None:
    """Check all settings and path syntax without creating directories."""
    _read(config)
    typer.echo("Configuration is valid.")


@config_app.command()
def show(config: ConfigFile) -> None:
    """Print the validated configuration as sorted JSON with resolved paths."""
    typer.echo(
        json.dumps(_read(config).model_dump(mode="json"), indent=2, sort_keys=True)
    )


data_app = typer.Typer(
    help="List, prepare, verify, validate and describe local benchmark datasets."
)
app.add_typer(data_app, name="data")


@contextmanager
def _store(config: Path) -> Iterator[DatasetStore]:
    from mlbench.data.loaders import DatasetStore

    settings = _read(config)
    try:
        yield DatasetStore(settings)
    except DatasetError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(2) from exc


@data_app.command("list")
def list_data(config: ConfigFile) -> None:
    """List manifest metadata, including datasets awaiting preparation."""
    with _store(config) as store:
        for d in store.manifest.datasets:
            typer.echo(
                f"{d.id}\t{d.task}\t{d.expected_rows}x{d.expected_columns}\t{d.name}"
            )


@data_app.command()
def prepare(
    identifier: str,
    source: Annotated[Path, typer.Option("--source", help="Original local CSV file.")],
    config: ConfigFile,
) -> None:
    """Publish a verified, byte-identical copy in the local raw directory."""
    with _store(config) as store:
        store.prepare(identifier, source)
        typer.echo(f"{identifier}: prepared")


def _verify(store: DatasetStore, identifier: str) -> str:
    frame = store.load(identifier)
    return f"{identifier}: verified {frame.shape[0]}x{frame.shape[1]}"


@data_app.command()
def verify(identifier: str, config: ConfigFile) -> None:
    """Verify one prepared file and its tabular structure."""
    with _store(config) as store:
        typer.echo(_verify(store, identifier))


@data_app.command("verify-all")
def verify_all(config: ConfigFile) -> None:
    """Verify every prepared dataset in manifest order."""
    with _store(config) as store:
        results = [_verify(store, d.id) for d in store.manifest.datasets]
        typer.echo("\n".join(results))


ReportFormat = Annotated[
    Literal["text", "json"], typer.Option("--format", help="Aggregate report format.")
]


def _emit_validation(
    reports: Sequence[ValidationReport | UnavailableDataset],
    output_format: str,
    *,
    single: bool,
) -> None:
    from mlbench.data.validation import UnavailableDataset

    if output_format == "json":
        entries = [report.as_dict() for report in reports]
        payload = entries[0] if single else entries
        typer.echo(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    else:
        for report in reports:
            if isinstance(report, UnavailableDataset):
                typer.echo(f"{report.dataset_id}: unavailable")
                typer.echo(f"  error {report.code}: {report.message}")
                continue
            typer.echo(
                f"{report.dataset_id}: {report.status} "
                f"({report.row_count} rows, {report.column_count} columns)"
            )
            for severity, issues in (
                ("error", report.errors),
                ("warning", report.warnings),
            ):
                for issue in issues:
                    column = f" [{issue.column}]" if issue.column else ""
                    typer.echo(
                        f"  {severity} {issue.code}{column} ({issue.count}): {issue.message}"
                    )
    if any(report.status in ("failed", "unavailable") for report in reports):
        raise typer.Exit(2)


@data_app.command("validate")
def validate_data(
    identifier: str, config: ConfigFile, output_format: ReportFormat = "text"
) -> None:
    """Verify one dataset, then report semantic errors and quality warnings."""
    from mlbench.data.validation import validate_dataset

    with _store(config) as store:
        report = validate_dataset(store, identifier)
    _emit_validation([report], output_format, single=True)


@data_app.command("validate-all")
def validate_all(config: ConfigFile, output_format: ReportFormat = "text") -> None:
    """Report each dataset in manifest order, including unavailable inputs."""
    from mlbench.data.validation import validate_batch

    with _store(config) as store:
        reports = validate_batch(store)
    _emit_validation(reports, output_format, single=False)


def _eda(config: Path, identifier: str | None) -> None:
    from mlbench.data.loaders import (
        DatasetIntegrityError,
        DatasetMissingError,
        DatasetStore,
    )
    from mlbench.eda import AnalysisError
    from mlbench.eda.reporting import generate_report

    try:
        settings = load_config(config)
        store = DatasetStore(settings)
    except (ConfigError, DatasetError):
        typer.echo("Error: Check the configuration and dataset manifest.", err=True)
        raise typer.Exit(2) from None

    identifiers = (
        [identifier]
        if identifier is not None
        else [d.id for d in store.manifest.datasets]
    )
    failed = False
    for key in identifiers:
        label = key if key in ("co2", "drug", "cancer") else "dataset"
        try:
            generate_report(store, key, settings.paths.artifact_dir)
        except DatasetMissingError:
            message = "Prepared file missing."
        except DatasetIntegrityError:
            message = "Prepared file failed integrity verification."
        except DatasetError:
            message = "Cannot verify the input or select its schema."
        except AnalysisError as exc:
            message = str(exc)
        except OSError:
            message = "Check access to the data and artifact directories."
        except Exception:
            # Protect paths and third-party diagnostics at the CLI boundary.
            message = "Unexpected report generation failure."
        else:
            typer.echo(f"{label}: created eda/{label}/report.md")
            continue
        failed = True
        typer.echo(f"Error: {label}: {message}", err=True)
    if failed:
        raise typer.Exit(2)


@data_app.command("eda")
def eda(identifier: str, config: ConfigFile) -> None:
    """Verify, validate and describe one dataset under the artifact directory."""
    _eda(config, identifier)


@data_app.command("eda-all")
def eda_all(config: ConfigFile) -> None:
    """Create independent descriptive reports in manifest order."""
    _eda(config, None)
