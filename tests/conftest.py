"""Small, self-contained local ingestion fixture."""

import hashlib
import json

import pytest

from mlbench.config import load_config


@pytest.fixture
def local_data(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    config = tmp_path / "settings.yaml"
    config.write_text(
        "random_seed: 1\nlogging: {level: INFO, format: text}\npaths: {data_dir: data, artifact_dir: out}\n"
    )
    source = tmp_path / "original.csv"
    manifest = root / "manifest.json"

    def write(content=b"x,y\r\n001,?\r\nNA,\r\n", **changes):
        source.write_bytes(content)
        entry = dict(
            id="demo",
            name="Synthetic",
            task="regression",
            original_filename="original.csv",
            canonical_filename="demo.csv",
            sha256=hashlib.sha256(content).hexdigest(),
            size_bytes=len(content),
            expected_rows=2,
            expected_columns=2,
            columns=["x", "y"],
            target="y",
            source_url=None,
            source_attribution=None,
            provenance_status="unverified",
            license_status="unverified",
            redistribution_status="unverified",
            limitations=[],
        )
        entry.update(changes)
        manifest.write_text(json.dumps({"version": 1, "datasets": [entry]}))
        return entry

    write()
    return load_config(config), config, source, manifest, write
