# Descriptive exploratory analysis

C05 describes the full, verified source files before the evaluation split exists.
Use these reports to check the scope, integrity and quality of the data. A class
share describes representation in the file. A conflict count flags a limitation
in the observations. Neither provides evidence about how well a model will work.

## Run locally

Install with `uv sync --locked` and [prepare the authorized files](../data/README.md).
Run from the checkout root with the display connected or disconnected.

```sh
uv run mlbench data eda co2 --config configs/default.yaml
uv run mlbench data eda drug --config configs/default.yaml
uv run mlbench data eda cancer --config configs/default.yaml
uv run mlbench data eda-all --config configs/default.yaml
```

Relative directories resolve from the selected YAML file's real parent.
The default output root is `artifacts/eda/`. Each dataset has its own directory
under `<artifact_dir>/eda/<dataset_id>/`.

| Relative file | Use |
| --- | --- |
| `summary.json` | Read the machine-readable aggregates, identity and validation report. |
| `report.md` | Review the field inventory, numeric table, class balance, issues and linked figures. |
| `figures/distributions.png` | Inspect univariate histograms or ordinal score counts. |
| `figures/categories.png` | Read separate categorical frequencies and classification target shares where applicable. |
| `figures/quality.png` | Review missing cells, excess rows, repeated profiles and conflicts in their own units. |

Open the Markdown report in a viewer that supports relative image links.
Keep the five files together. All outputs are local and private. Use the
ignored default artifact directory or a private directory outside the checkout.
Never use a dataset directory for output.

### Input and publication contract

1. Configuration and manifest errors stop the command with exit 2 before
   dataset work. Existing results remain untouched in this case.
2. Each requested ID goes through the C03 store and the C04 contract. Ingestion
   verifies the bytes, UTF-8 structure, ordered columns and dimensions.
   Analysis uses the exact frame checked by validation. A semantic error
   blocks publication. Documented warnings remain in the report.
3. For a recognized dataset, a managed previous report moves to
   `.previous-<dataset_id>` beside the normal destination before the attempt.
   The new five files are staged together on the same filesystem and published
   by a directory rename. Only a successful replacement retires the backup.
   On an input or rendering failure the last success stays in the hidden
   directory, separate from current results. The next successful run clears it.
4. Unknown output trees, unexpected files and linked output directories are
   refused. Keep personal notes elsewhere. Use one writer per local output
   tree. After an interruption inspect hidden staging directories and any
   previous result before retrying. Back up files you need to keep.
5. The CLI writes short success messages to stdout and safe failures to stderr.
   Exit 0 includes warnings. A failed operation returns 2. A batch proceeds
   in manifest order after a dataset failure and returns 2 if any entry fails.
   Inspect the exit status for the current attempt. Use `data validate` for
   the failing input's detailed validation result.

## Statistical conventions

The JSON contains the C04 [validation fields](data_validation.md), report
version, task, input SHA-256 and byte count, limitations and a column mapping.
The report records all fields, including constants. It has no timestamps,
host paths, sample identifiers or raw records.

- The missing percentage is 100 times the missing count divided by all rows.
  Only the exact BareNuc question mark is a permitted missing token. It stays
  in the original frame and is omitted from that column's numeric summaries.
  Unexpected nulls, invalid values and empty frames fail validation.
- Observed values have equal weight, including duplicate rows. Numeric fields
  use NumPy float64 arithmetic. The mean is arithmetic. Sample standard
  deviation divides the sum of squared deviations by n − 1. Quartiles and
  the median interpolate linearly at zero-based rank (n − 1) × p for
  p = 0.25, 0.50 and 0.75. An empty observed column has count zero and
  null numeric estimates. A singleton has null standard deviation.
- Non-finite inputs, numeric overflow or unusable bin edges block the report.
  JSON rejects non-finite numbers and uses sorted keys. Markdown displays
  up to three decimals for numeric estimates, two for percentages and an
  em dash for undefined statistics. JSON retains the computed precision.
- Category cardinality counts observed values. Frequencies use schema levels,
  including zero counts. Class percentages use all rows. Open text is limited
  to cardinality. The identifier contributes only missingness and C04 group
  statistics. Numeric grouping for quality counts keeps C04's exact keys.
- Repeated profiles count groups, each once. Conflicts count groups with
  multiple targets. Exact duplicate counts measure full rows beyond their
  first occurrence. Quality counts can overlap.

## Reading the figures

Each chart uses aggregate data from the same summary. Histograms use twelve
equal-width bins across the observed range, or one for a constant. Left edges
are included and only the final right edge is included. JSON stores the edges
and counts. Bars start at zero. Long category lists are ordered by decreasing
count with label order breaking ties. Pictures use Matplotlib's noninteractive
Agg canvas, a fixed style and stable PNG metadata. Repeated runs in the same
locked environment are intended to match. Font and renderer differences can
change pixels on other platforms.

| Dataset | Interpretation |
| --- | --- |
| CO₂ | Report all 13 fields. The historical cohort covers one model year. Read engine displacement in litres, consumption in L/100 km, combined economy in mpg and emissions in g/km. Cylinders use discrete counts. Make and model are open labels. Avoid extrapolating these ratings to newer test cycles. |
| Drug | Use the four observed predictors and the five original labels. Inspect age in years and the marginal counts for sex, blood pressure, cholesterol and drug class. The file lacks Na_to_K. Keep duplicate and conflicting profiles visible. |
| Cancer | Keep ID out of the nine predictor summaries. Compare scores 1–10 using a common count scale. Treat ordinal means and quartiles as descriptions of the codes, with no assumption that score gaps have clinical meaning. Preserve the two original class codes and inspect repeated ID statistics separately. |

Health-related data are for education only. These summaries offer no basis
for diagnosis or prescribing.

## Boundary before the evaluation split

Looking at predictor relationships with the target on the full sample could
allow future test outcomes to influence design decisions. This stage uses only
univariate summaries and existing quality counts. It computes no correlations,
predictor-by-outcome plots, rankings or feature importance. It makes no
selection, imputation, filtering, encoding, scaling or resampling decisions.
Reserve model-guiding analysis for development observations after the split
is frozen. Keep the held-out observations out of that analysis.
