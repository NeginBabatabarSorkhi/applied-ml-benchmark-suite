# Applied ML Benchmark Suite

This project will benchmark vehicle CO₂ emission regression, five-class drug label
classification, and binary breast cancer cell classification. The health-related
tasks are educational exercises. Their outputs are unsuitable for diagnosis,
prescribing, or clinical decisions.

Checkpoint C01 introduces the installable `mlbench` package, version metadata,
development tooling, and package contract tests. Data ingestion, preprocessing,
training, evaluation, services, and dashboards are future work.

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
