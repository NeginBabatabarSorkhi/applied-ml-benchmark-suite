"""Public CLI and publication tests using only synthetic inputs."""

import json

import pytest
from typer.testing import CliRunner

from mlbench.cli import app
from mlbench.eda import reporting


def run(config, *args):
    result = CliRunner().invoke(app, ["data", *args, "--config", str(config)])
    for secret in ("PRIVATE", "123456789", "Traceback", str(config.parent)):
        assert secret not in result.output
    return result


def snapshot(folder):
    return {
        p.relative_to(folder).as_posix(): p.read_bytes()
        for p in folder.rglob("*")
        if p.is_file()
    }


def test_complete_batch_reproducible_under_configured_root(
    eda_data, monkeypatch, tmp_path
):
    store, config, artifacts = eda_data()
    before = snapshot(store.data_dir)
    monkeypatch.chdir(tmp_path.parent)
    batch = run(config, "eda-all")
    assert batch.exit_code == 0 and not batch.stderr
    assert [line.split(":")[0] for line in batch.stdout.splitlines()] == [
        "cancer",
        "drug",
        "co2",
    ]
    first = snapshot(artifacts)
    assert len(first) == 15
    for dataset in store.manifest.datasets:
        prefix = f"eda/{dataset.id}/"
        payload = json.loads(first[prefix + "summary.json"])
        assert payload["input"] == {
            "sha256": dataset.sha256,
            "size_bytes": dataset.size_bytes,
        }
        assert payload["status"] == "passed_with_warnings"
        validation = run(config, "validate", dataset.id, "--format", "json")
        for field, value in json.loads(validation.stdout).items():
            assert payload[field] == value
        report = first[prefix + "report.md"].decode()
        assert dataset.sha256 in report
        assert "PRIVATE" not in report and "123456789" not in report
        for image in ("categories.png", "distributions.png", "quality.png"):
            assert f"(figures/{image})" in report
            assert first[prefix + "figures/" + image].startswith(b"\x89PNG")
    assert run(config, "eda", "drug").exit_code == 0
    assert first == snapshot(artifacts)
    assert snapshot(store.data_dir) == before


@pytest.mark.parametrize(
    ("cause", "message"),
    [("missing", "missing"), ("corrupt", "integrity"), ("semantic", "Semantic")],
)
def test_one_failure_keeps_both_neighbors(eda_data, cause, message):
    changes = {"drug": ["-1,F,LOW,HIGH,PRIVATE"]} if cause == "semantic" else {}
    store, config, artifacts = eda_data(**changes)
    drug = store.data_dir / "raw" / "drug.csv"
    if cause == "missing":
        drug.unlink()
    elif cause == "corrupt":
        drug.write_bytes(drug.read_bytes().replace(b"drugA", b"drugY"))
    single = run(config, "eda", "drug")
    assert single.exit_code == 2 and not single.stdout
    assert not artifacts.exists()
    batch = run(config, "eda-all")
    assert batch.exit_code == 2 and message in batch.stderr
    assert batch.stdout.index("cancer") < batch.stdout.index("co2")
    assert {p.name for p in (artifacts / "eda").iterdir()} == {"co2", "cancer"}


def test_stale_success_retires_and_recovers(eda_data):
    store, config, artifacts = eda_data()
    assert run(config, "eda", "drug").exit_code == 0
    root = artifacts / "eda"
    original = snapshot(root / "drug")
    raw = store.data_dir / "raw" / "drug.csv"
    data = raw.read_bytes()
    raw.unlink()
    assert run(config, "eda", "drug").exit_code == 2
    assert not (root / "drug").exists()
    assert snapshot(root / ".previous-drug") == original
    raw.write_bytes(data)
    assert run(config, "eda", "drug").exit_code == 0
    assert snapshot(root / "drug") == original
    assert not (root / ".previous-drug").exists()


@pytest.mark.parametrize("error", [OSError, RuntimeError])
def test_plot_failure_cleans_stage_and_redacts_messages(eda_data, monkeypatch, error):
    _, config, artifacts = eda_data()

    def fail(summary, directory):
        directory.mkdir()
        (directory / "broken.png").write_bytes(b"partial")
        raise error("PRIVATE")

    monkeypatch.setattr(reporting, "plot_summary", fail)
    result = run(config, "eda", "co2")
    assert result.exit_code == 2 and result.stderr and not result.stdout
    assert not list((artifacts / "eda").iterdir())


@pytest.mark.parametrize("fault", ["unknown", "config", "manifest", "data_root"])
def test_safe_rejections(eda_data, fault):
    store, config, artifacts = eda_data()
    args = ["eda-all"]
    if fault == "unknown":
        args = ["eda", "../../PRIVATE"]
    elif fault == "config":
        config.write_text("invalid: PRIVATE")
    elif fault == "manifest":
        (store.data_dir / "manifest.json").write_text("PRIVATE")
    else:
        config.write_text(
            config.read_text().replace("artifact_dir: out", "artifact_dir: data")
        )
    result = run(config, *args)
    assert result.exit_code == 2 and result.stderr and not result.stdout
    assert not artifacts.exists() and not (store.data_dir / "eda").exists()


def test_refuse_unrelated_output(eda_data):
    _, config, artifacts = eda_data()
    dest = artifacts / "eda" / "cancer"
    dest.mkdir(parents=True)
    (dest / "notes.txt").write_text("PRIVATE")
    assert run(config, "eda", "cancer").exit_code == 2
    assert snapshot(dest) == {"notes.txt": b"PRIVATE"}


@pytest.mark.parametrize("relative", ["eda", "eda/drug"])
def test_refuse_output_symlink(eda_data, relative, tmp_path):
    _, config, artifacts = eda_data()
    link = artifacts / relative
    link.parent.mkdir(parents=True)
    outside = tmp_path / "other"
    outside.mkdir()
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symlinks are unavailable")
    assert run(config, "eda", "drug").exit_code == 2
    assert not list(outside.iterdir())


def test_clean_single_and_rerun_with_new_identity(eda_data):
    _, config, artifacts = eda_data(
        drug=["25,F,LOW,HIGH,drugA", "62,M,HIGH,NORMAL,drugX"]
    )
    assert run(config, "eda", "drug").exit_code == 0
    target = artifacts / "eda" / "drug" / "summary.json"
    initial = json.loads(target.read_text())
    assert initial["status"] == "passed" and initial["warnings"] == []
    store, _, _ = eda_data(drug=["31,F,LOW,NORMAL,drugB"])
    assert run(config, "eda", "drug").exit_code == 0
    final = json.loads(target.read_text())
    assert final["input"] != initial["input"] and final["row_count"] == 1
    assert final["input"]["sha256"] == store.manifest.select("drug").sha256
    assert "No warnings." not in (target.parent / "report.md").read_text(
        encoding="utf-8"
    )


def test_preserve_foreign_files_within_prior_result(eda_data):
    _, config, artifacts = eda_data()
    assert run(config, "eda", "drug").exit_code == 0
    extra = artifacts / "eda" / "drug" / "figures" / "notes.txt"
    extra.write_text("PRIVATE")
    before = snapshot(artifacts)
    assert run(config, "eda", "drug").exit_code == 2
    assert snapshot(artifacts) == before
