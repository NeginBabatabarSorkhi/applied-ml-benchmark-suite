"""Configuration parsing and path contracts."""

from pathlib import Path

import pytest

from mlbench.config import ConfigError, load_config

DEFAULT = Path(__file__).resolve().parents[1] / "configs/default.yaml"


def test_default_config(tmp_path, monkeypatch):
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    source = cfg / "benchmark.yaml"
    source.write_bytes(DEFAULT.read_bytes())
    monkeypatch.chdir(cfg)
    a = load_config(Path("benchmark.yaml"))
    monkeypatch.chdir(tmp_path)
    assert a == load_config(Path("cfg/benchmark.yaml"))
    assert a.random_seed == 42
    assert (a.logging.level, a.logging.format) == ("INFO", "text")
    assert a.paths.data_dir == tmp_path / "data"
    assert a.paths.artifact_dir == tmp_path / "artifacts"
    assert list(tmp_path.iterdir()) == [cfg]


def test_absolute_directory(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text(
        DEFAULT.read_text().replace("../data", (tmp_path / "input").as_posix())
    )
    assert load_config(p).paths.data_dir == tmp_path / "input"


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("42", "-1", "random_seed"),
        ("42", "!!int ''", "Invalid YAML"),
        ("42", "4294967296", "random_seed"),
        ("42", "true", "random_seed"),
        ("42", "'42'", "random_seed"),
        ("INFO", "TRACE", "logging.level"),
        ("text", "xml", "logging.format"),
        ("  level:", "  extra: 1\n  level:", "logging.extra"),
        ("random_seed:", "other: 3\nrandom_seed:", "other"),
        ("../data", "22", "paths.data_dir"),
        ("../data", "''", "paths.data_dir"),
        ("../data", "['unexpected']", "paths.data_dir"),
        ("42", "42\nrandom_seed: 7", "Duplicate YAML key"),
        ("42", "42\n17: value", "keys must be strings"),
        ("42", "[broken", "Invalid YAML"),
        ("42", "!!python/name:builtins.print ''", "Invalid YAML"),
        ("random_seed: 42", "", "random_seed"),
    ],
)
def test_bad_inputs(tmp_path, old, new, error):
    p = tmp_path / "custom.yaml"
    p.write_text(DEFAULT.read_text().replace(old, new))
    with pytest.raises(ConfigError) as caught:
        load_config(p)
    assert error in str(caught.value)


def test_missing_unreadable_or_empty(tmp_path):
    p = tmp_path / "config.yaml"
    with pytest.raises(ConfigError, match="not found"):
        load_config(p)
    p.write_bytes(b"\xff")
    with pytest.raises(ConfigError, match="UTF-8"):
        load_config(p)
    p.write_text("")
    with pytest.raises(ConfigError, match="document"):
        load_config(p)
