"""Command-line entry points for inspecting configuration."""

import json
from pathlib import Path
from typing import Annotated

import typer

from mlbench import __version__
from mlbench.config import BenchmarkConfig, ConfigError, load_config
from mlbench.logging import configure_logging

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
