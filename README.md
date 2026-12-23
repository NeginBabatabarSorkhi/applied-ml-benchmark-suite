# Applied ML Benchmark Suite

This project will benchmark vehicle CO₂ emission regression, five-class drug label
classification, and binary breast cancer cell classification. The health-related
tasks are educational exercises. Their outputs are unsuitable for diagnosis,
prescribing, or clinical decisions.

Checkpoint C03 adds local dataset preparation, SHA-256 verification, and
byte-identified tabular loading to the existing configuration and logging CLI.
Preprocessing, splitting, training, evaluation, and inference are future work.

```sh
uv sync --locked
uv run mlbench data list --config configs/default.yaml
```

Listing needs only the public manifest. For preparation and verification of
authorized local files, see the [dataset inventory](data/README.md) and
[provenance evidence](docs/data_provenance.md).

## Try the CLI

From the repository root, run `uv sync --locked` and then:

```sh
uv run mlbench --help
uv run mlbench --version
uv run mlbench config validate --config configs/default.yaml
uv run mlbench config show --config configs/default.yaml
uv run python -m mlbench --help
```

The example uses seed 42, INFO-level text diagnostics, and the repository's
`data/` and `artifacts/` directories. Choose JSON diagnostics by setting
`logging.format` to `json`. All settings are required. Relative directory
values are anchored to the YAML file's directory. The commands validate
settings without creating directories or opening datasets. The show command
prints sorted JSON to stdout. Diagnostics go to stderr.

## Development setup

Install Python 3.12 and uv, then run these commands from the repository root.
The checkout includes the resolved development environment in `uv.lock`.

```sh
uv sync --locked
uv run python -c "import mlbench; print(mlbench.__version__)"
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest --cov=mlbench --cov-report=term-missing
```

See [development notes](docs/development.md) for the build, test conventions,
and local reference material policy.
