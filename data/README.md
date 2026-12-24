# Local dataset inventory

The public inventory is `manifest.json`. Store approved input bytes locally at the
paths below, relative to the configured data directory.

| ID | Canonical file | Records × columns | Target |
| --- | --- | --- | --- |
| co2 | raw/co2.csv | 1,067 × 13 | CO2EMISSIONS |
| drug | raw/drug.csv | 200 × 5 | Drug |
| cancer | raw/cancer.csv | 699 × 11 | Class |

The checkout configuration already points at this directory. For a separate
private store, copy the reviewed manifest into that directory as
`manifest.json` and set `paths.data_dir` in your YAML. A relative directory is
resolved against the real parent of that YAML file. The manifest is trusted
metadata from the reviewed checkout. A matching digest authenticates bytes
relative to that manifest.

Supply each original explicitly. Replace each quoted example path with the
location of your authorized local copy.

```sh
uv run mlbench data list --config configs/default.yaml
uv run mlbench data prepare co2 --source "originals/FuelConsumptionCo2(2).csv" --config configs/default.yaml
uv run mlbench data prepare drug --source "originals/drug200(2).csv" --config configs/default.yaml
uv run mlbench data prepare cancer --source "originals/cell_samples(2).csv" --config configs/default.yaml
uv run mlbench data verify co2 --config configs/default.yaml
uv run mlbench data verify drug --config configs/default.yaml
uv run mlbench data verify cancer --config configs/default.yaml
uv run mlbench data verify-all --config configs/default.yaml
```

Preparation checks length and SHA-256, writes a private temporary file, and
publishes the finished bytes with an exclusive hard link. The local filesystem
must support hard links. Repeating preparation with identical bytes succeeds.
A different destination file produces an error and stays intact. A normal
failure cleans up its temporary file; a process killed mid-write may leave a
hidden temporary file in the ignored raw directory.

List reads only metadata. Verify loads the file and reports its shape. Raw CSVs
and academic materials stay private. The health-related tasks are educational
and unsuitable for prescribing or diagnosis. See [provenance](../docs/data_provenance.md).

## Validate local data

Run `uv run mlbench data validate-all --config configs/default.yaml --format json`
after preparing the inputs. C03 verifies byte identity and table structure.
C04 then checks values, class labels, repeated profiles and identifiers.

A batch returns one entry per dataset in manifest order. A missing file gives
that entry the status `unavailable` and the command exits with `2`. The other
reports remain available. A completed report with semantic errors also leads
to `2`. Warnings alone return `0`.

The original files produce warnings for a constant model year, repeated
records, conflicting labels, repeated sample identifiers and documented
missing markers. The [validation guide](../docs/data_validation.md) gives
exact counts, counting conventions and a recovery example.

## Describe prepared files

Run `uv run mlbench data eda-all --config configs/default.yaml` or replace
`eda-all` with `eda co2`, `eda drug` or `eda cancer`. Each command rechecks
file identity and semantics before it computes summaries. Only documented
warnings may pass. Failed datasets return exit 2 and a batch continues.

Keep `summary.json`, `report.md` and the three figures together in the private
`artifacts/eda/<dataset_id>/` directory. The raw files remain untouched.
The [EDA guide](../docs/eda.md) explains missing markers, identifier privacy,
repeated runs and the restriction to pre-split descriptive work.
