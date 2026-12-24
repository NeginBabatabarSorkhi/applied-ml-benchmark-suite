# Dataset validation

Use validation to decide whether a prepared table satisfies its schema and
to identify limitations that remain in the observations. The validator reads
through the C03 store. It checks the reviewed manifest, file size, SHA-256,
UTF-8 CSV structure, ordered headers and dimensions before interpreting values.

## Commands and exit codes

Prepare files using the [local inventory](../data/README.md). From the repository
root, run any of the following commands.

```sh
uv run mlbench data validate co2 --config configs/default.yaml
uv run mlbench data validate drug --config configs/default.yaml --format json
uv run mlbench data validate cancer --config configs/default.yaml
uv run mlbench data validate-all --config configs/default.yaml --format json
```

| Outcome | Exit | Output |
| --- | ---: | --- |
| All entries pass, including warnings | 0 | Completed reports on stdout |
| Semantic validation fails | 2 | Completed reports on stdout, including errors and measured counts |
| A batch entry cannot be loaded or matched to a schema | 2 | Its unavailable result and every other result on stdout |
| A single requested input cannot be loaded or selected | 2 | Diagnostic on stderr, no report |
| Invalid options, configuration or global manifest | 2 | Diagnostic on stderr, no report |

The default text format summarizes each result and its issues. With
`--format json`, the single command emits one object. The batch emits a single
array containing one object per manifest entry in the manifest's order.
Processing continues after each expected dataset failure, including when
several files fail. Check the exit status **and** read the reports. Unexpected
programming errors propagate so that they can be investigated.

A complete report includes the dataset ID, schema version, dimensions, status,
structured errors and warnings, per-column counts, duplicates, conflicts,
constants, classification distribution and identifier statistics where
applicable. Keys are sorted, issues follow the schema order and output omits
timestamps, local paths and row values.

### Unavailable results

If the middle file is missing, the first and third entries still contain their
own results. The middle entry has exactly this form.

```json
{
  "dataset_id": "drug",
  "errors": [
    {
      "code": "DATASET_MISSING",
      "message": "The prepared file is missing."
    }
  ],
  "status": "unavailable"
}
```

The unavailable entry omits row counts, column counts, statistics and schema
version because the semantic report could not be produced. Its code indicates
the next check.

| Code | Recovery |
| --- | --- |
| `DATASET_MISSING` | Prepare the authorized source with `data prepare` and rerun validation. |
| `INTEGRITY_MISMATCH` | Check the file size and digest against the reviewed manifest. Investigate any change before preparing a replacement. |
| `DATASET_UNAVAILABLE` | Check file access, CSV structure, dataset ID, target and task. Run `data verify` for ingestion diagnostics. |

## Semantic rules

### Schema version 1.0

- **CO₂** uses all 13 fields. Model year, cylinder count and the whole-number
  combined MPG field require positive integers. Displacement, fuel consumption
  in city, highway and combined operation, and CO₂ in g/km require finite
  positive numbers for this fuel-burning vehicle cohort. The target accepts
  fractions. These rules follow the measured quantities and the representation
  in this release. The sample extrema impose no bounds. Make and model are
  open printable text labels without surrounding whitespace. Vehicle class,
  transmission and fuel type use the exact observed vocabularies in
  `schemas.py` (16 classes, 22 transmissions and D/E/X/Z). The single model
  year 2014 is a constant-feature warning. A different positive year alone is
  valid. See the [Canadian 2014 fuel consumption guide](https://publications.gc.ca/collections/collection_2014/rncan-nrcan/M141-5-2014-eng.pdf).
- **Drug** uses Age, Sex, BP, Cholesterol and Drug. Age is a nonnegative integer
  in years. The observed span of 15 to 74 provides a warning threshold only.
  The observed release vocabularies are F/M, HIGH/LOW/NORMAL, HIGH/NORMAL,
  and exactly drugA, drugB, drugC, drugX, drugY respectively. The four input
  fields define a profile. No sodium-to-potassium measurement is present.
- **Cancer** uses the digit string ID as an opaque sample key, preserving leading
  zeros. The nine predictors Clump, UnifSize, UnifShape, MargAdh, SingEpiSize,
  BareNuc, BlandChrom, NormNucl and Mit each require integers from 1 through 10.
  Class accepts the original codes 2 and 4. The ordinal and class rules follow
  the [UCI Wisconsin Original variable definitions](https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original).
  The observed maximum for Mit is 8. Values 9 and 10 remain valid.

These references explain field semantics. See [provenance](data_provenance.md)
for the evidence available for these specific copies.

### Severity and counting

A report with no issues is `passed`. Warnings alone give
`passed_with_warnings`. Any semantic error gives `failed`. An error prevents
the table from satisfying the contract. A warning records a retained quality
limitation. Several issues may refer to the same observation.

| Severity | Code | Counted event |
| --- | --- | --- |
| Error | `EMPTY_DATASET`, `INVALID_COLUMNS` | Empty frame or mismatch in ordered schema columns |
| Error | `MISSING_REQUIRED` | Blank string, native null, or unexpected question mark |
| Error | `INVALID_TYPE`, `INVALID_DOMAIN` | Invalid representation or a value outside the permitted domain |
| Warning | `MISSING_MARKER` | Exact `?` in BareNuc |
| Warning | `OUTSIDE_OBSERVED_RANGE` | Valid age outside the observed sample range |
| Warning | `CONSTANT_COLUMN` | One distinct valid, nonmissing value in a column |
| Warning | `DUPLICATE_ROW` | Full row beyond its first occurrence |
| Warning | `DUPLICATE_PROFILE`, `CONFLICTING_TARGET` | Repeated predictor group or group with several valid targets |
| Warning | `REPEATED_ID`, `CONFLICTING_ID_TARGET` | Repeated sample key or key with several valid labels |

Every field is required. The exact BareNuc marker contributes to missing
counts and participates literally in profiles. It is excluded from constant
detection. All other missing values are errors. An absent, reordered, extra or
repeated column prevents safe assignment of values. Direct frame validation
then returns a structural error with empty field mappings and null group counts.

### Numeric equality and raw duplicates

- Exact row comparisons retain every input field, including target and ID.
  The DataFrame index is ignored. C03 reads strings, so `30` and `030`
  distinguish otherwise identical full rows. Three exact copies count as two
  excess rows.
- Profile comparisons exclude target and identifier. The validator creates
  temporary keys for valid values. Integers `30`, `030` and `+30` share one
  integer key. Real tokens `2.0`, `2.00` and `2e0` share one exact decimal
  key. Decimal keys are constructed from the input text without rounding or
  tolerance. Numeric targets and constant detection use the same equality.
- Text, categorical labels and identifier spellings remain literal and
  case-sensitive. Identifiers `7` and `007` remain distinct. Invalid predictors
  and unexpected missing predictors exclude the corresponding row from
  profile grouping. Invalid targets contribute neither to conflict sets nor to
  the classification distribution. All permitted classes appear, including
  those with zero count.
- A repeated profile counts once regardless of group size. A group with two or
  more distinct valid targets contributes one conflict. For identifiers,
  `distinct` counts unique keys, `repeated_groups` counts keys seen at least
  twice and `excess_rows` counts all occurrences after the first. The same
  conflict rule applies separately to the identifier groups.

## Findings for the original inputs

| ID | Shape | Excess full rows | Repeated profiles | Conflicting profiles | Other observations |
| --- | --- | ---: | ---: | ---: | --- |
| co2 | 1,067 × 13 | 0 | 0 | 0 | MODELYEAR constant at 2014 |
| drug | 200 × 5 | 12 | 20 | 11 | Four observed predictors |
| cancer | 699 × 11 | 8 | 48 | 0 | 16 BareNuc markers and 46 repeated IDs |

All three inputs pass with warnings. Drug labels occur 23, 16, 16, 54 and
91 times for drugA, drugB, drugC, drugX and drugY respectively. Cancer has
458 labels coded 2 and 241 coded 4. Its 645 distinct identifiers account
for 54 excess ID occurrences. Four repeated identifiers have conflicting
labels. The nine-predictor comparison yields zero conflicting groups.

## Boundaries

These counts describe the three files pinned by the manifest. The schema
uses release-specific vocabularies. New releases require separate review.
Integer fields accept an optional sign and digits. Real fields also accept
decimal points and exponents, subject to the existing finite positive range
check. Comparisons use exact decimal text after that check. Original string
representations can only be distinguished when the caller preserved them.

Validation preserves the frame, its index, dtypes, order and raw files.
It determines neither the correct label in a conflict nor the reason for
missingness. Decisions about cleaning, splitting, features and training are
outside this stage. The health-related benchmarks are educational only.
