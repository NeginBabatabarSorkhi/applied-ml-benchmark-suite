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


@pytest.fixture
def eda_data(local_data):
    """Build matching CSVs and a deliberately non-alphabetical manifest."""

    from mlbench.data.loaders import DatasetStore
    from mlbench.data.schemas import get_schema

    settings, config, _, manifest, write = local_data
    root = settings.paths.data_dir / "raw"
    root.mkdir()
    samples = {
        "cancer": [
            "00123456789,1,2,3,4,5,?,7,8,9,2",
            "00123456789,1,2,3,4,5,3,7,8,9,4",
            "123456789,1,2,3,4,5,5,7,8,9,4",
        ],
        "drug": [
            "20,F,HIGH,NORMAL,drugA",
            "020,F,HIGH,NORMAL,drugB",
            "40,M,LOW,HIGH,drugY",
            "40,M,LOW,HIGH,drugY",
        ],
        "co2": [
            "2016,PRIVATE-MAKE,PRIVATE-MODEL,COMPACT,2,4,A6,X,7,5,6,40,130",
            "2016,PRIVATE-MAKE,ANOTHER-MODEL,MINIVAN,3,6,A8,Z,9,6,7,32,175",
        ],
    }

    def build(**overrides):
        entries = []
        for key, rows in (samples | overrides).items():
            schema = get_schema(key)
            names = [c.name for c in schema.columns]
            content = ("\n".join([",".join(names), *rows]) + "\n").encode()
            entry = write(
                content,
                id=key,
                canonical_filename=f"{key}.csv",
                task=schema.task,
                expected_rows=len(rows),
                expected_columns=len(names),
                columns=names,
                target=schema.target.name,
                limitations=["PRIVATE-NOTE"],
            )
            entries.append(entry)
            (root / f"{key}.csv").write_bytes(content)
        manifest.write_text(json.dumps({"version": 1, "datasets": entries}))
        return DatasetStore(settings), config, settings.paths.artifact_dir

    return build
