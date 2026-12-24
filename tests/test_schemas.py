"""Schema identities, column domains, and missing-value policies."""

from pathlib import Path

import pandas as pd
import pytest

from mlbench.data import DatasetError
from mlbench.data.manifest import load_manifest
from mlbench.data.schemas import CANCER, CO2, DRUG, get_schema
from mlbench.data.validation import validate_frame


def table(schema, *rows):
    return pd.DataFrame(rows, columns=[c.name for c in schema.columns], dtype=object)


CAR = [
    "2014",
    "TEST",
    "EXAMPLE",
    "COMPACT",
    "2.1",
    "4",
    "A6",
    "X",
    "8.5",
    "6.0",
    "7.0",
    "40",
    "180",
]
DRUG_ROW = ["30", "F", "LOW", "HIGH", "drugX"]
CELL = ["00007", *["3"] * 9, "2"]


def test_schemas_match_c03_public_manifest():
    manifest = load_manifest(Path(__file__).resolve().parents[1] / "data")
    for entry in manifest.datasets:
        schema = get_schema(entry.id)
        assert tuple(c.name for c in schema.columns) == entry.columns
        assert schema.target.name == entry.target
        assert schema.task == entry.task
    with pytest.raises(DatasetError):
        get_schema("unknown")


@pytest.mark.parametrize(
    ("name", "bad", "code"),
    [
        ("MODELYEAR", "2014.5", "INVALID_TYPE"),
        ("MAKE", " ", "MISSING_REQUIRED"),
        ("MAKE", 3, "INVALID_TYPE"),
        ("MODEL", "Sample\nmodel", "INVALID_DOMAIN"),
        ("VEHICLECLASS", "UNKNOWN", "INVALID_DOMAIN"),
        ("ENGINESIZE", "NaN", "INVALID_TYPE"),
        ("ENGINESIZE", float("inf"), "INVALID_TYPE"),
        ("CYLINDERS", "0", "INVALID_DOMAIN"),
        ("CYLINDERS", True, "INVALID_TYPE"),
        ("TRANSMISSION", "Auto", "INVALID_DOMAIN"),
        ("FUELTYPE", "other", "INVALID_DOMAIN"),
        ("FUELCONSUMPTION_CITY", "-2", "INVALID_DOMAIN"),
        ("FUELCONSUMPTION_HWY", "1e9999", "INVALID_DOMAIN"),
        ("FUELCONSUMPTION_COMB", "-inf", "INVALID_TYPE"),
        ("FUELCONSUMPTION_COMB_MPG", "2.3", "INVALID_TYPE"),
        ("CO2EMISSIONS", "0", "INVALID_DOMAIN"),
        ("CO2EMISSIONS", "unavailable", "INVALID_TYPE"),
        ("CO2EMISSIONS", pd.NA, "MISSING_REQUIRED"),
    ],
)
def test_co2_fields(name, bad, code):
    frame = table(CO2, CAR)
    frame.at[0, name] = bad
    report = validate_frame("co2", frame)
    assert report.status == "failed"
    assert [(e.column, e.code, e.count) for e in report.errors] == [(name, code, 1)]


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("Age", "-1"),
        ("Age", False),
        ("Age", "1.5"),
        ("Sex", "f"),
        ("BP", "low"),
        ("Cholesterol", "LOW"),
        ("Drug", "DrugY"),
        ("Drug", "drugD"),
        ("Drug", "?"),
    ],
)
def test_drug_domains(name, bad):
    frame = table(DRUG, DRUG_ROW)
    frame.at[0, name] = bad
    result = validate_frame("drug", frame)
    assert [issue.column for issue in result.errors] == [name]


def test_age_outside_observed_sample_is_only_a_warning():
    report = validate_frame(
        "drug", table(DRUG, DRUG_ROW, ["85", "M", "HIGH", "NORMAL", "drugA"])
    )
    assert [i.code for i in report.warnings] == ["OUTSIDE_OBSERVED_RANGE"]
    assert not report.errors


@pytest.mark.parametrize("column", [c.name for c in CANCER.predictors])
def test_ordinal_range_is_inclusive(column):
    frame = table(CANCER, *([CELL] * 5))
    frame[column] = ["0", "1", "10", "11", "3.5"]
    result = validate_frame("cancer", frame)
    assert result.invalid_type_counts[column] == 1
    assert result.invalid_domain_counts[column] == 2
    assert result.missing_counts[column] == 0


def test_marker_is_literal_and_column_specific():
    frame = table(CANCER, *([CELL] * 5))
    frame["BareNuc"] = ["?", "", None, " ? ", "1"]
    frame["Mit"] = ["?", "5", "5", "8", "9"]
    before = frame.copy(deep=True)
    report = validate_frame("cancer", frame)
    assert report.missing_counts["BareNuc"] == 3
    assert report.invalid_type_counts["BareNuc"] == 1
    assert report.missing_counts["Mit"] == 1
    assert [i.count for i in report.warnings if i.code == "MISSING_MARKER"] == [1]
    assert {
        e.column: e.count for e in report.errors if e.code == "MISSING_REQUIRED"
    } == {"BareNuc": 2, "Mit": 1}
    pd.testing.assert_frame_equal(frame, before)


def test_malformed_id_and_class_are_not_echoed_or_counted_as_labels():
    frame = table(CANCER, CELL, ["private-id", *CELL[1:-1], "private-class"])
    report = validate_frame("cancer", frame)
    assert report.invalid_type_counts["ID"] == 1
    assert report.invalid_domain_counts["Class"] == 1
    assert report.target_distribution == {"2": 1, "4": 0}
    assert report.conflicting_target_groups == 0
    assert "private" not in report.to_json()


def test_numeric_class_codes():
    frame = table(CANCER, CELL, CELL)
    frame["Class"] = [2, 4]
    assert validate_frame("cancer", frame).target_distribution == {"2": 1, "4": 1}
