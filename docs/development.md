# Development

Use Python 3.12 and uv from the repository root. Setuptools discovers packages
under `src/`. The project table in `pyproject.toml` owns the version. At import
time, `mlbench` reads the installed distribution metadata. Runtime dependencies
will be added when a benchmark needs them.

## Install and verify

Generate the initial lock with `uv lock`. Review and commit the resolved lock
with the project configuration. For subsequent installations run
`uv lock --check` and `uv sync --locked`. The default development group includes
Ruff, mypy, pytest, pytest-cov, and pre-commit. An ordinary wheel installation
needs none of these tools.

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -v
uv run pytest --cov=mlbench --cov-report=term-missing
uv build
```

Ruff targets Python 3.12 with an 88-character formatting width and checks
imports, common errors, unsafe idioms, and obsolete syntax. Mypy uses strict
mode for package code. Pytest discovers tests under `tests/` and uses importlib
mode to exercise installed imports. Coverage includes branches and missing
lines. Keep tests independent of working directory, external services,
and private data.

In a Git checkout, use `uv run pre-commit install` and
`uv run pre-commit run --all-files`. The first run downloads pinned hygiene
hooks. Local Ruff hooks use the project's locked development environment.

## Data, artifacts, and version control

All paths below are relative to the repository root.

| Material | Location and Git behavior |
| --- | --- |
| Local datasets | Git ignores everything inside `data/raw/`, `data/processed/`, `data/private/`, `data/interim/`, `data/external/`, and `datasets/`. It also ignores files matching `*.csv`, `*.tsv`, `*.parquet`, or `*.xlsx` directly inside `data/`. |
| Dataset documentation and manifests | Keep shareable descriptions and provenance metadata in paths such as `data/README.md` and `data/manifest.json`. Both are eligible for version control. |
| Generated models and experiment results | Use the ignored root directories `models/`, `artifacts/`, `outputs/`, `runs/`, and `mlruns/`. |
| Source modules and synthetic test fixtures | Paths such as `src/mlbench/data/loaders.py`, `src/mlbench/models/registry.py`, and `tests/fixtures/example.csv` are eligible for version control. Use synthetic records in shared test fixtures. |

Keep legacy notebooks, figures, academic documents, and audit inventories
outside the checkout or in an ignored root directory such as `local_reference/`,
`legacy_reference/`, `legacy/`, or `private/`. Preserve original files byte for
byte. Verify dataset origins, attribution, permissions, and redistribution terms
before publication. The code license and licenses for legacy materials remain
pending.
