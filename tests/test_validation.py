"""Semantic contracts, privacy boundaries, and quality-count conventions."""

import json

import pandas as pd
import pytest

from mlbench.data.schemas import CANCER, CO2, DRUG
from mlbench.data.validation import GroupStats, validate_frame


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


def test_constant_year_and_no_hardcoded_numeric_extrema():
    other = [
        "2014",
        "OTHER",
        "ANOTHER",
        "VAN - CARGO",
        "9.5",
        "16",
        "M5",
        "D",
        "34",
        "22",
        "31",
        "10",
        "650.5",
    ]
    report = validate_frame("co2", table(CO2, CAR, other))
    assert report.status == "passed_with_warnings"
    assert report.constant_columns == ["MODELYEAR"]
    assert report.target_distribution is None
    assert report.identifiers is None
    assert report.exact_duplicate_rows == report.duplicate_profile_groups == 0


def test_valid_table_without_warnings():
    report = validate_frame(
        "drug", table(DRUG, DRUG_ROW, ["50", "M", "HIGH", "NORMAL", "drugY"])
    )
    assert report.status == "passed"
    assert not report.errors and not report.warnings


def test_duplicates_conflicts_and_target_spelling():
    frame = table(
        DRUG,
        DRUG_ROW,
        DRUG_ROW,
        DRUG_ROW,
        [*DRUG_ROW[:-1], "drugA"],
        ["53", "M", "NORMAL", "NORMAL", "drugB"],
        ["53", "M", "NORMAL", "NORMAL", "drugB"],
    )
    before = frame.copy(deep=True)
    report = validate_frame("drug", frame)
    assert report.exact_duplicate_rows == 3
    assert report.duplicate_profile_groups == 2
    assert report.conflicting_target_groups == 1
    assert report.target_distribution == {
        "drugA": 1,
        "drugB": 2,
        "drugC": 0,
        "drugX": 3,
        "drugY": 0,
    }
    assert report.status == "passed_with_warnings"
    assert {"DUPLICATE_ROW", "DUPLICATE_PROFILE", "CONFLICTING_TARGET"} <= {
        i.code for i in report.warnings
    }
    pd.testing.assert_frame_equal(frame, before)


def test_id_is_excluded_from_profiles_and_included_in_full_rows():
    a = ["00123456789", *["1"] * 9, "2"]
    b = ["9876543210", *a[1:-1], "4"]
    c = [a[0], *["10"] * 9, "4"]
    frame = table(CANCER, a, a, b, c)
    frame["BareNuc"] = "?"
    frame.index = [10, 4, 4, 9]
    before = frame.copy(deep=True)
    report = validate_frame("cancer", frame)
    assert report.status == "passed_with_warnings"
    assert report.identifiers == GroupStats(2, 1, 2, 1)
    assert report.duplicate_profile_groups == 1
    assert report.conflicting_target_groups == 1
    assert report.exact_duplicate_rows == 1
    assert report.target_distribution == {"2": 2, "4": 2}
    assert report.missing_counts["BareNuc"] == 4
    assert "BareNuc" not in report.constant_columns
    assert "CONFLICTING_ID_TARGET" in {i.code for i in report.warnings}
    encoded = report.to_json()
    assert a[0] not in encoded and b[0] not in encoded
    assert json.loads(encoded) == report.as_dict()
    assert encoded == validate_frame("cancer", frame.iloc[::-1]).to_json()
    pd.testing.assert_frame_equal(frame, before)


def test_structure_errors_and_empty_frame():
    frame = table(DRUG, DRUG_ROW)
    for malformed in (
        frame.drop(columns="Drug"),
        frame.assign(Na_to_K="x"),
        frame.iloc[:, ::-1],
        frame.rename(columns={"Sex": "Age"}),
    ):
        result = validate_frame("drug", malformed)
        assert result.errors[0].code == "INVALID_COLUMNS"
        assert result.exact_duplicate_rows is None
    assert validate_frame("drug", frame.iloc[:0]).errors[0].code == "EMPTY_DATASET"


def test_integer_spellings_share_a_profile_but_preserve_raw_duplicates():
    rows = [
        [age, "F", "LOW", "HIGH", label]
        for age, label in [
            ("30", "drugA"),
            ("030", "drugB"),
            ("+30", "drugA"),
            ("30", "drugA"),
        ]
    ]
    frame = table(DRUG, *rows)
    frame.index = [12, 2, 2, 5]
    before = frame.copy(deep=True)
    result = validate_frame("drug", frame)
    assert not result.errors
    assert result.exact_duplicate_rows == 1
    assert result.duplicate_profile_groups == result.conflicting_target_groups == 1
    assert "Age" in result.constant_columns
    pd.testing.assert_frame_equal(frame, before)


def test_decimal_comparison_preserves_arbitrarily_close_values():
    frame = table(CO2, CAR, CAR, CAR, CAR)
    frame["ENGINESIZE"] = ["2.0", "2.00", "2e0", "2.00000000000000000000000000000001"]
    frame["CO2EMISSIONS"] = [
        "180",
        "180.00",
        "1.8e2",
        "180.00000000000000000000000000000001",
    ]
    before = frame.copy(deep=True)
    report = validate_frame("co2", frame)
    assert not report.errors
    assert report.exact_duplicate_rows == report.conflicting_target_groups == 0
    assert report.duplicate_profile_groups == 1
    assert "ENGINESIZE" not in report.constant_columns
    assert "CO2EMISSIONS" not in report.constant_columns
    equal = validate_frame("co2", frame.iloc[:3])
    assert {"ENGINESIZE", "CO2EMISSIONS"} <= set(equal.constant_columns)
    assert equal.duplicate_profile_groups == 1 and equal.conflicting_target_groups == 0
    pd.testing.assert_frame_equal(frame, before)
    same_profile = frame.assign(ENGINESIZE="2")
    assert validate_frame("co2", same_profile).conflicting_target_groups == 1


def test_sample_ids_are_opaque_and_the_allowed_marker_participates():
    cells = table(CANCER, ["7", *["1"] * 9, "2"], ["007", *["01"] * 9, "4"])
    cells["BareNuc"] = "?"
    result = validate_frame("cancer", cells)
    assert not result.errors
    assert result.identifiers == GroupStats(2, 0, 0, 0)
    assert result.duplicate_profile_groups == result.conflicting_target_groups == 1
    assert result.exact_duplicate_rows == 0
    assert result.missing_counts["BareNuc"] == 2
    assert "Clump" in result.constant_columns
    assert {"BareNuc", "ID"}.isdisjoint(result.constant_columns)


@pytest.mark.parametrize("bad", ["-1", "bad", "", None])
def test_unusable_predictors_cannot_form_valid_profiles(bad):
    frame = table(DRUG, DRUG_ROW, DRUG_ROW)
    frame["Age"] = [bad, bad]
    frame["Drug"] = ["drugA", "drugB"]
    result = validate_frame("drug", frame)
    assert result.errors
    assert result.duplicate_profile_groups == result.conflicting_target_groups == 0
    assert "Age" not in result.constant_columns


def test_text_and_categorical_keys_preserve_spelling():
    frame = table(CO2, CAR, CAR, CAR)
    frame["MODEL"] = ["Test", "TEST", "001"]
    result = validate_frame("co2", frame)
    assert not result.errors and result.duplicate_profile_groups == 0
    assert "MODEL" not in result.constant_columns
