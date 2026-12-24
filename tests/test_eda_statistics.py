"""Descriptive statistics over synthetic verified snapshots."""

import json
import math

import pandas as pd
import pytest

from mlbench.eda import AnalysisError
from mlbench.eda.reporting import markdown
from mlbench.eda.statistics import NumericStats, describe_numeric, summarize


def test_linear_quantiles_and_sample_deviation():
    s = describe_numeric([4, 1, 3, 2])
    assert s == NumericStats(
        4, 2.5, pytest.approx(math.sqrt(5 / 3)), 1, 1.75, 2.5, 3.25, 4
    )
    assert describe_numeric([0, 0]).std == 0
    assert describe_numeric([8]).std is None
    assert describe_numeric([]) == NumericStats(0)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, 1e308])
def test_non_finite_or_overflowing_statistics_are_rejected(bad):
    with pytest.raises(AnalysisError):
        describe_numeric([bad, bad])


def test_class_balance_duplicates_and_conflicts(eda_data):
    store, _, _ = eda_data()
    summary = summarize(store, "drug")
    age = summary.columns["Age"]
    assert age.numeric.mean == 30
    assert age.numeric.count == 4 and sum(age.histogram.counts) == 4
    assert summary.columns["BP"].frequencies == {"HIGH": 2, "LOW": 2, "NORMAL": 0}
    assert summary.columns["BP"].cardinality == 2
    assert summary.columns["Drug"].frequencies == {
        "drugA": 1,
        "drugB": 1,
        "drugC": 0,
        "drugX": 0,
        "drugY": 2,
    }
    assert summary.columns["Drug"].frequencies == summary.validation.target_distribution
    assert summary.validation.exact_duplicate_rows == 1
    assert summary.validation.duplicate_profile_groups == 2
    assert summary.validation.conflicting_target_groups == 1
    assert "50.00%" in markdown(summary)


def test_ordinal_markers_and_opaque_ids(eda_data):
    store, _, _ = eda_data()
    result = summarize(store, "cancer")
    assert result.columns["ID"].role == "identifier"
    assert result.columns["ID"].numeric is result.columns["ID"].frequencies is None
    assert result.columns["Class"].numeric is None
    assert result.validation.identifiers.distinct == 2
    assert result.validation.identifiers.conflicting_target_groups == 1
    field = result.columns["BareNuc"]
    assert field.kind == "ordinal"
    assert field.missing_count == 1 and field.missing_percent == pytest.approx(100 / 3)
    assert field.numeric.count == 2 and field.numeric.mean == 4
    assert field.frequencies["3"] == field.frequencies["5"] == 1
    assert sum(field.frequencies.values()) == 2
    assert "123456789" not in result.to_json() + markdown(result)


def test_empty_observed_column_and_singleton_serialize_as_null(eda_data):
    store, _, _ = eda_data(cancer=["001,1,1,1,1,1,?,1,1,1,2"])
    summary = summarize(store, "cancer")
    encoded = summary.to_json()
    assert "NaN" not in encoded and "Infinity" not in encoded
    fields = json.loads(encoded)["columns"]
    assert fields["BareNuc"]["missing_percent"] == 100
    assert fields["BareNuc"]["numeric"]["count"] == 0
    assert fields["BareNuc"]["numeric"]["mean"] is None
    assert fields["Clump"]["numeric"]["std"] is None
    assert "—" in markdown(summary)


def test_one_snapshot_immutable_and_deterministic(eda_data, monkeypatch):
    store, _, _ = eda_data()
    frame = store.load("co2")
    frame.index = [7, 2]
    before = frame.copy(deep=True)
    calls = []

    def load(key):
        calls.append(key)
        return frame

    monkeypatch.setattr(store, "load", load)
    result = summarize(store, "co2")
    assert calls == ["co2"]
    assert len(result.columns) == 13
    assert "MODELYEAR" in result.validation.constant_columns
    assert result.columns["MAKE"].cardinality == 1
    assert result.columns["MODEL"].cardinality == 2
    assert result.columns["CYLINDERS"].frequencies == {"4": 1, "6": 1}
    assert result.columns["CO2EMISSIONS"].numeric.mean == 152.5
    assert result.columns["CO2EMISSIONS"].unit == "g/km"
    assert result.columns["MODEL"].frequencies is None
    encoded = result.to_json()
    assert "PRIVATE" not in encoded + markdown(result)
    assert "2016" in markdown(result)
    assert encoded == summarize(store, "co2").to_json()
    assert json.loads(encoded)["input"]["sha256"] == store.manifest.select("co2").sha256
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize("bad", ["", "NaN", "inf", "unknown", "-1"])
def test_failed_validation_blocks_analysis(eda_data, bad):
    store, _, _ = eda_data(drug=[f"{bad},F,LOW,HIGH,drugA"])
    with pytest.raises(AnalysisError, match="Semantic"):
        summarize(store, "drug")


def test_empty_frame_is_rejected(eda_data, monkeypatch):
    store, _, _ = eda_data()
    frame = store.load("drug").iloc[:0]
    monkeypatch.setattr(store, "load", lambda _: frame)
    with pytest.raises(AnalysisError, match="Semantic"):
        summarize(store, "drug")
