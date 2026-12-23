"""Command-line entry points for inspecting configuration."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from mlbench import __version__
from mlbench.config import BenchmarkConfig, ConfigError, load_config
from mlbench.data import DatasetError
from mlbench.logging import configure_logging

if TYPE_CHECKING:
    from mlbench.data.loaders import DatasetStore

app = typer.Typer(
    help="Inspect the Applied ML Benchmark Suite configuration.",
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


data_app = typer.Typer(help="List, prepare and verify local benchmark datasets.")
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
