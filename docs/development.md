# Development

Use Python 3.12 and uv from the repository root. Setuptools discovers packages
under `src/`. The project table in `pyproject.toml` owns the version. At import
time, `mlbench` reads the installed distribution metadata. C02 uses Pydantic for schema validation, PyYAML for parsing,
and Typer for the command-line interface. C03 adds pandas for ingestion and pandas-stubs for strict type checking.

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

## Configuration and CLI

Copy `configs/default.yaml` from the checkout or use the following complete
example when working with an installed wheel. Pass the file explicitly.

```yaml
random_seed: 42
logging:
  level: INFO
  format: text
paths:
  data_dir: ../data
  artifact_dir: ../artifacts
```

| Field | Accepted values |
| --- | --- |
| `random_seed` | Integer from 0 to 4294967295 inclusive. Booleans and numeric strings are invalid. |
| `logging.level` | DEBUG, INFO, WARNING, ERROR, or CRITICAL (uppercase). |
| `logging.format` | `text` or `json`. |
| `paths.data_dir`, `paths.artifact_dir` | Non-empty directory path strings in native OS syntax. |

The example supplies the defaults. The parser requires every field and rejects
unknown fields, duplicate keys, and unsafe YAML object tags. It reads a single
UTF-8 document. A relative `--config` argument is located from the caller's
working directory. Relative directory values are resolved against the real
parent of the configuration file (after following symlinks). Absolute values
stay absolute. Resolution normalizes existing symlinks and allows missing
directories. Shell variables and home-directory shortcuts are literal text.

```sh
mlbench --version
mlbench config validate --config configs/default.yaml
mlbench config show --config configs/default.yaml
python -m mlbench --help
```

Success returns exit code 0. Configuration and usage errors return 2.
Validation checks syntax, types, and path resolution. It does not check dataset
provenance, directory permissions, or directory contents. Show prints the
effective settings as sorted JSON with absolute paths. Treat this output as local
configuration information when sharing terminal transcripts.

## Diagnostic logging

Call `load_config(Path(...))` from `mlbench.config`, then pass the returned
`.logging` settings to `configure_logging` from `mlbench.logging`. Both CLI
configuration commands do this explicitly. Importing the package does neither.

```python
from pathlib import Path

from mlbench.config import load_config
from mlbench.logging import configure_logging

settings = load_config(Path("configs/default.yaml"))
logger = configure_logging(settings.logging)
logger.info("Configuration validated", extra={"attempt": 1})
```

The named `mlbench` logger and its children emit diagnostics to stderr. Repeated
configuration updates the package handler and keeps root handlers intact. Text
records contain UTC time, severity, logger name, and message. JSON records use
the keys `timestamp`, `level`, `logger`, and `message`. UTC times use ISO 8601
with millisecond precision and a trailing Z. The optional context keys
`attempt` and `elapsed_ms` accept nonnegative integers. Other extra fields are
omitted. For exceptions, both formats include only the exception type alongside
the caller's message. Use fixed operational messages without private paths,
credentials, personal identifiers, dataset values, or raw exception text.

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

## Verified ingestion

Use a reviewed manifest in the configured data directory. Version 1 has a
`datasets` array with unique IDs and canonical filenames. Each entry declares
the task, source and local names, exact byte length, lowercase SHA-256, positive
dimensions, ordered unique headers, target and known limitations. Source URL and
attribution are nullable. Provenance can be verified, probable or unverified.
License identification and redistribution have independent statuses. Unknown
fields and invalid paths fail validation. Canonical filenames are portable CSV
basenames beneath the fixed `raw/` child.

```python
from pathlib import Path
from mlbench.config import load_config
from mlbench.data.loaders import DatasetStore

store = DatasetStore(load_config(Path("configs/default.yaml")))
frame = store.load("cancer")
```

The loader reads a byte snapshot, checks its length and SHA-256, decodes UTF-8,
and checks the ordered header, target, CSV quoting and record widths. pandas
parses the same snapshot with string fields, NA inference disabled, and blank
lines retained for validation. A short record is rejected before pandas can pad
it. Leading zeros, empty fields, question marks, row order and duplicate records
are preserved. Parsing and validation use memory proportional to file size;
this implementation targets the three small benchmark inputs.

On POSIX, directory descriptors and no-follow opens anchor operations to the
configured store. On Windows, native path and link checks require a private
store whose directory tree is controlled by the user. Both require regular
input files and a local filesystem supporting hard links for publication.
Verification returns only dataset IDs and shapes. Expected input errors return
exit code 2 on stderr. Review [local preparation](../data/README.md) for all
commands. Synthetic tests exercise ingestion without private data or network.

## Dataset validation

Use the verified store for ordinary work. The CLI and Python API load through
the same manifest and byte checks. A file with an unexpected digest fails
ingestion before the semantic checks run. A matching digest alone says
nothing about value domains or label consistency.

```python
from pathlib import Path

from mlbench.config import load_config
from mlbench.data.loaders import DatasetStore
from mlbench.data.validation import validate_dataset

store = DatasetStore(load_config(Path("configs/default.yaml")))
report = validate_dataset(store, "cancer")
print(report.to_json())
```

For a synthetic table, call `validate_frame(dataset_id, frame)` directly.
It accepts small samples. C03 owns the original record counts. The validator
reads the frame in its original column order and leaves the index, dtypes,
values and rows intact.

For a batch, call `validate_batch(store)` from `mlbench.data.validation`. It
returns a list of `ValidationReport` and `UnavailableDataset` results in
manifest order. The latter carries a fixed diagnostic for an expected input
failure. The CLI writes one JSON array for the batch. Exit `0` includes
warning-only results. Any failed or unavailable entry gives exit `2`.

The [validation guide](data_validation.md) defines the schema rules, numeric
comparison keys, raw duplicate counts, issue codes, and CLI contract.
Keep regression fixtures synthetic. Run the focused suite with
`uv run pytest tests/test_schemas.py tests/test_validation.py tests/test_validation_cli.py`.

## Descriptive analysis

The `mlbench.eda` package uses three layers. The CLI imports them only for
EDA commands. The [EDA guide](eda.md) describes the output and analysis limits.

- `statistics.summarize(store, dataset_id)` calls `load_validated` to obtain
  a single C03 frame and C04 report. It rejects errors and computes typed
  aggregates on temporary values. NumPy is a direct dependency for quantiles,
  sample deviation and histogram binning.
- `plots.plot_summary` accepts aggregates only. Matplotlib renders three PNGs
  through unmanaged Agg figures and releases the artists even on failure.
- `reporting.generate_report` renders Markdown and deterministic JSON, stages
  figures and publishes a complete dataset directory. Paths come from the
  validated configuration. Keep generated output in the ignored artifact tree.

```python
from pathlib import Path

from mlbench.config import load_config
from mlbench.data.loaders import DatasetStore
from mlbench.eda.reporting import generate_report

settings = load_config(Path("configs/default.yaml"))
store = DatasetStore(settings)
destination = generate_report(store, "drug", settings.paths.artifact_dir)
```

Run `uv run pytest tests/test_eda_statistics.py tests/test_eda_plots.py tests/test_eda_cli.py`
for isolated synthetic checks. Preserve full-file descriptive scope. Outcome-guided
decisions require a frozen evaluation split and development-only data.
