# Applied ML Benchmark Suite

This project will benchmark vehicle CO₂ emission regression, five-class drug label
classification, and binary breast cancer cell classification. The health-related
tasks are educational exercises. Their outputs are unsuitable for diagnosis,
prescribing, or clinical decisions.

C05 creates descriptive reports and static figures for the three original
datasets. Each report uses a verified file snapshot and its semantic validation
result. It preserves all rows, original field values and documented warnings.
Preprocessing, splitting, training, evaluation, and inference are future work.

```sh
uv sync --locked
uv run mlbench data list --config configs/default.yaml
```

Listing needs only the public manifest. For preparation and verification of
authorized local files, see the [dataset inventory](data/README.md) and
[provenance evidence](docs/data_provenance.md).

## Validate prepared datasets

After following the local preparation instructions, run the following commands
from the repository root.

```sh
uv run mlbench data verify-all --config configs/default.yaml
uv run mlbench data validate drug --config configs/default.yaml
uv run mlbench data validate-all --config configs/default.yaml --format json
```

Both validation commands return `0` for success, including warnings, and `2`
for semantic errors or expected input failures. A semantic failure still
produces a report. Once configuration and the manifest load, `validate-all`
emits a result for every entry in manifest order. With `--format json`, read
the complete array even when the command exits with `2`. An `unavailable`
entry contains a safe error and omits measurement fields.

See the [validation guide](docs/data_validation.md) for grouping rules,
dataset findings, and the complete output contract.

## Describe the source files

After local preparation, run one dataset or the full manifest.

```sh
uv run mlbench data eda co2 --config configs/default.yaml
uv run mlbench data eda drug --config configs/default.yaml
uv run mlbench data eda cancer --config configs/default.yaml
uv run mlbench data eda-all --config configs/default.yaml
```

Open `artifacts/eda/<dataset_id>/report.md` alongside `summary.json` and the
three PNG figures. Keep these outputs private. Warnings allow publication.
An unavailable or invalid input returns exit 2. The batch still processes
the other datasets.

Whole-file summaries describe the sample before splitting. Reserve
model-guiding analyses for the development partition after the evaluation
split is frozen. See the [EDA guide](docs/eda.md) for conventions and reruns.

## Try the configuration CLI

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
