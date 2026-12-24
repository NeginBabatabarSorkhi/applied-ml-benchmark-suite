"""Use C03 manifest fixtures to exercise C04 through Typer and the store."""

import json

import pytest
from typer.testing import CliRunner

from mlbench.cli import app
from mlbench.data import DatasetError
from mlbench.data.loaders import DatasetStore
from mlbench.data.schemas import get_schema
from mlbench.data.validation import validate_dataset


@pytest.fixture
def prepared(local_data):
    settings, config, source, manifest, write = local_data
    write(
        b"Age,Sex,BP,Cholesterol,Drug\n30,F,LOW,HIGH,drugA\n30,F,LOW,HIGH,drugB\n",
        id="drug",
        canonical_filename="drug.csv",
        task="multiclass_classification",
        expected_columns=5,
        columns=["Age", "Sex", "BP", "Cholesterol", "Drug"],
        target="Drug",
    )
    store = DatasetStore(settings)
    store.prepare("drug", source)
    return store, config, manifest


def invoke(config, *args):
    return CliRunner().invoke(app, ["data", *args, "--config", str(config)])


def test_validate_and_validate_all(prepared):
    store, config, _ = prepared
    raw = store.data_dir / "raw" / "drug.csv"
    before = raw.read_bytes()
    text = invoke(config, "validate", "drug")
    assert text.exit_code == 0 and "CONFLICTING_TARGET" in text.stdout
    single = invoke(config, "validate", "drug", "--format", "json")
    assert single.exit_code == 0 and not single.stderr
    assert single.stdout == validate_dataset(store, "drug").to_json() + "\n"
    batch = invoke(config, "validate-all", "--format", "json")
    assert batch.exit_code == 0 and not batch.stderr
    assert json.loads(batch.stdout) == [json.loads(single.stdout)]
    assert raw.read_bytes() == before


def test_semantic_errors_reach_cli_only_after_verification(local_data):
    settings, config, source, _, write = local_data
    write(
        b"Age,Sex,BP,Cholesterol,Drug\n-1,M,LOW,HIGH,secret-label\n",
        id="drug",
        canonical_filename="drug.csv",
        task="multiclass_classification",
        expected_columns=5,
        expected_rows=1,
        columns=["Age", "Sex", "BP", "Cholesterol", "Drug"],
        target="Drug",
    )
    DatasetStore(settings).prepare("drug", source)
    assert invoke(config, "verify", "drug").exit_code == 0
    for args in [("validate", "drug"), ("validate-all",)]:
        result = invoke(config, *args, "--format", "json")
        assert result.exit_code == 2
        assert "secret-label" not in result.output and "Traceback" not in result.output
        payload = json.loads(result.stdout)
        report = payload[0] if isinstance(payload, list) else payload
        assert report["status"] == "failed"
        assert [issue["column"] for issue in report["errors"]] == ["Age", "Drug"]


def test_integrity_errors_do_not_create_semantic_reports(prepared):
    store, config, _ = prepared
    raw = store.data_dir / "raw" / "drug.csv"
    raw.write_bytes(b"corrupted")
    for args in [("validate", "drug"), ("validate", "unknown")]:
        result = invoke(config, *args, "--format", "json")
        assert result.exit_code == 2 and not result.stdout
        assert "Error:" in result.stderr and "Traceback" not in result.stderr
    raw.unlink()
    assert invoke(config, "validate", "drug").exit_code == 2


def test_manifest_contract_and_bad_option(prepared):
    store, config, manifest = prepared
    assert invoke(config, "validate", "drug", "--format", "xml").exit_code == 2
    data = json.loads(manifest.read_text())
    data["datasets"][0]["target"] = "Sex"
    manifest.write_text(json.dumps(data))
    assert invoke(config, "validate", "drug").exit_code == 2
    with pytest.raises(DatasetError, match="Unknown dataset"):
        validate_dataset(store, "unknown")


@pytest.fixture
def batch_store(local_data):
    """Prepare a synthetic manifest in a deliberately non-alphabetical order."""
    settings, config, source, manifest, write = local_data
    samples = {
        "co2": "2014,TEST,MODEL,COMPACT,2.0,4,A6,X,7,5,6,40,130",
        "drug": "30,F,HIGH,NORMAL,drugA",
        "cancer": "00090123,1,1,1,1,1,?,1,1,1,2",
    }

    def build(*, semantic_error=False, schema_error=False, malformed_csv=False):
        entries = []
        raw = settings.paths.data_dir / "raw"
        raw.mkdir(exist_ok=True)
        for key in ("cancer", "drug", "co2"):
            schema = get_schema(key)
            columns = [column.name for column in schema.columns]
            row = samples[key]
            if key == "drug" and semantic_error:
                row = "-1,F,HIGH,NORMAL,private-label"
            if key == "drug" and malformed_csv:
                row = "invalid,record"
            content = (",".join(columns) + "\n" + row + "\n").encode()
            entry = write(
                content,
                id=key,
                canonical_filename=f"{key}.csv",
                task=schema.task,
                expected_rows=1,
                expected_columns=len(columns),
                columns=columns,
                target=schema.target.name,
            )
            if key == "drug" and schema_error:
                entry["target"] = "Sex"
            entries.append(entry)
            (raw / entry["canonical_filename"]).write_bytes(source.read_bytes())
        manifest.write_text(json.dumps({"version": 1, "datasets": entries}))
        return config, raw

    return build


def batch_json(config, code):
    result = invoke(config, "validate-all", "--format", "json")
    assert result.exit_code == code and not result.stderr
    assert "private-label" not in result.output and "00090123" not in result.output
    assert str(config.parent) not in result.output
    results = json.loads(result.stdout)
    assert [r["dataset_id"] for r in results] == ["cancer", "drug", "co2"]
    return results


def test_successful_batch_matches_individual_reports_in_manifest_order(batch_store):
    config, _ = batch_store()
    results = batch_json(config, 0)
    for result in results:
        single = invoke(config, "validate", result["dataset_id"], "--format", "json")
        assert single.exit_code == 0 and json.loads(single.stdout) == result
    assert all(r["status"] == "passed_with_warnings" for r in results)


@pytest.mark.parametrize(
    ("failure", "code"),
    [
        ("missing", "DATASET_MISSING"),
        ("checksum", "INTEGRITY_MISMATCH"),
        ("schema", "DATASET_UNAVAILABLE"),
        ("malformed", "DATASET_UNAVAILABLE"),
    ],
)
def test_unavailable_middle_dataset_keeps_other_results(batch_store, failure, code):
    config, raw = batch_store(
        schema_error=failure == "schema", malformed_csv=failure == "malformed"
    )
    drug = raw / "drug.csv"
    if failure == "missing":
        drug.unlink()
    elif failure == "checksum":
        drug.write_bytes(drug.read_bytes().replace(b"drugA", b"drugB"))
    first, middle, last = batch_json(config, 2)
    assert first["status"] == last["status"] == "passed_with_warnings"
    assert first["missing_counts"]["BareNuc"] == 1
    assert last["column_count"] == 13
    assert set(middle) == {"dataset_id", "status", "errors"}
    assert middle["status"] == "unavailable" and middle["errors"][0]["code"] == code
    assert set(middle["errors"][0]) == {"code", "message"}
    text = invoke(config, "validate-all")
    assert text.exit_code == 2
    assert "drug: unavailable" in text.stdout and code in text.stdout
    assert (
        text.stdout.index("cancer:")
        < text.stdout.index("drug:")
        < text.stdout.index("co2:")
    )


def test_batch_continues_after_semantic_error_and_preserves_report(batch_store):
    config, _ = batch_store(semantic_error=True)
    first, failed, last = batch_json(config, 2)
    assert first["status"] == last["status"] == "passed_with_warnings"
    single = invoke(config, "validate", "drug", "--format", "json")
    assert single.exit_code == 2 and json.loads(single.stdout) == failed
    assert failed["status"] == "failed" and failed["row_count"] == 1
    assert failed["invalid_domain_counts"]["Age"] == 1
    for args in [("validate", "drug"), ("validate-all",)]:
        result = invoke(config, *args)
        assert result.exit_code == 2 and "INVALID_DOMAIN" in result.stdout


def test_batch_includes_unavailable_failed_and_successful_results(batch_store):
    config, raw = batch_store(semantic_error=True)
    (raw / "cancer.csv").unlink()
    results = batch_json(config, 2)
    assert [r["status"] for r in results] == [
        "unavailable",
        "failed",
        "passed_with_warnings",
    ]
    assert results == batch_json(config, 2)


def test_batch_handles_all_unavailable_inputs_and_protects_error_details(
    batch_store, monkeypatch
):
    config, _ = batch_store()

    def fail_load(self, identifier):
        raise DatasetError("private-label: confidential parser message")

    monkeypatch.setattr(DatasetStore, "load", fail_load)
    reports = batch_json(config, 2)
    assert all(r["status"] == "unavailable" for r in reports)
    assert "confidential" not in json.dumps(reports)


@pytest.mark.parametrize("broken", ["config", "manifest"])
def test_global_input_failure_suppresses_batch_output(batch_store, broken):
    config, raw = batch_store()
    path = config if broken == "config" else raw.parent / "manifest.json"
    path.write_text("[private-label")
    result = invoke(config, "validate-all", "--format", "json")
    assert result.exit_code == 2 and not result.stdout
    assert "Error:" in result.stderr and "Traceback" not in result.stderr
    assert "private-label" not in result.stderr
