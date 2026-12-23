"""Exercise versioned dataset identities independently of the bundled originals."""

import json

import pytest

from mlbench.data import DatasetError
from mlbench.data.manifest import load_manifest


def test_manifest_round_trip(local_data):
    cfg, _, _, _, _ = local_data
    manifest = load_manifest(cfg.paths.data_dir)
    assert manifest.version == 1
    assert manifest.select("demo").columns == ("x", "y")
    with pytest.raises(DatasetError, match="Unknown dataset"):
        manifest.select("other")


@pytest.mark.parametrize(
    "changes",
    [
        {"sha256": "A" * 64},
        {"sha256": "0" * 63},
        {"expected_columns": True},
        {"expected_rows": "2"},
        {"columns": ["x", "x"]},
        {"expected_columns": 3},
        {"target": "missing"},
        {"extra": 3},
        {"canonical_filename": "../x.csv"},
        {"canonical_filename": "raw/foo.csv"},
        {"canonical_filename": r"..\x.csv"},
        {"canonical_filename": "C:foo.csv"},
        {"original_filename": "/a.csv"},
        {"canonical_filename": "CON.csv"},
        {"id": "../x"},
        {"redistribution_status": "maybe"},
        {"source_url": "file:///x"},
        {"task": "unknown"},
    ],
)
def test_bad_entry(local_data, changes):
    cfg, _, _, _, write = local_data
    write(**changes)
    with pytest.raises(DatasetError, match="Invalid dataset manifest"):
        load_manifest(cfg.paths.data_dir)


@pytest.mark.parametrize(
    "second", [{}, {"id": "other", "canonical_filename": "Demo.csv"}]
)
def test_duplicate_identity(local_data, second):
    cfg, _, _, manifest, write = local_data
    entry = write()
    manifest.write_text(json.dumps({"version": 1, "datasets": [entry, entry | second]}))
    with pytest.raises(DatasetError, match="Duplicate"):
        load_manifest(cfg.paths.data_dir)


@pytest.mark.parametrize(
    "document",
    ['{"version":2,"datasets":[]}', '{"version":1,"version":2}', "not json", "[]"],
)
def test_bad_document(local_data, document):
    cfg, _, _, manifest, _ = local_data
    manifest.write_text(document)
    with pytest.raises(DatasetError):
        load_manifest(cfg.paths.data_dir)


def test_missing_manifest(local_data):
    cfg, _, _, manifest, _ = local_data
    manifest.unlink()
    with pytest.raises(DatasetError, match="manifest missing"):
        load_manifest(cfg.paths.data_dir)
