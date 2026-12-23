"""Verify parsing, byte integrity, and no-clobber publication."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from mlbench.data import DatasetError
from mlbench.data.loaders import DatasetStore
from mlbench.data.manifest import load_manifest


def test_concurrent_preparation(local_data):
    cfg, _, source, _, _ = local_data
    store = DatasetStore(cfg)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: store.prepare("demo", source), range(8)))
    dest = cfg.paths.data_dir / "raw" / "demo.csv"
    assert list(dest.parent.iterdir()) == [dest]
    assert dest.read_bytes() == source.read_bytes()
    assert store.load("demo").values.tolist() == [["001", "?"], ["NA", ""]]


def test_missing_and_modified_files(local_data):
    cfg, _, source, _, _ = local_data
    store = DatasetStore(cfg)
    with pytest.raises(DatasetError, match="missing"):
        store.load("demo")
    store.prepare("demo", source)
    dest = cfg.paths.data_dir / "raw" / "demo.csv"
    content = source.read_bytes().replace(b"001", b"002")
    dest.write_bytes(content)
    with pytest.raises(DatasetError, match="checksum mismatch"):
        store.load("demo")
    with pytest.raises(DatasetError, match="refusing overwrite"):
        store.prepare("demo", source)
    assert dest.read_bytes() == content
    assert list(dest.parent.iterdir()) == [dest]


def test_bad_source(local_data):
    cfg, _, source, _, _ = local_data
    store = DatasetStore(cfg)
    source.write_bytes(b"different")
    with pytest.raises(DatasetError, match="checksum mismatch"):
        store.prepare("demo", source)
    assert not (cfg.paths.data_dir / "raw").exists()
    source.unlink()
    with pytest.raises(DatasetError, match="regular file"):
        store.prepare("demo", source)


@pytest.mark.parametrize(
    ("content", "error"),
    [
        (b"x,y\n1,2\n", "row or column count"),
        (b"y,x\n1,2\n", "ordered headers"),
        (b"x,y,z\n1,2,3\n", "column count"),
        (b"x,z\n1,2\n", "target"),
        (b"x,y\n1,2,3\n", "width"),
        (b"x,y\n1\n", "width"),
        (b'x,y\n"unclosed', "malformed CSV"),
        (b"x,y\n1,\xff\n", "UTF-8"),
    ],
)
def test_structure_after_digest_matches(local_data, content, error):
    cfg, _, source, _, write = local_data
    write(content)
    store = DatasetStore(cfg)
    store.prepare("demo", source)
    with pytest.raises(DatasetError, match=error):
        store.load("demo")


@pytest.mark.parametrize("link", ["manifest", "raw", "leaf"])
def test_link_escape(local_data, tmp_path, link):
    cfg, _, source, manifest, _ = local_data
    root = cfg.paths.data_dir
    other = tmp_path / "elsewhere"
    other.mkdir()
    raw = root / "raw"
    if link == "manifest":
        target = other / "manifest.json"
        manifest.rename(target)
        path = manifest
    elif link == "raw":
        target = other
        path = raw
        (target / "demo.csv").write_bytes(source.read_bytes())
    else:
        raw.mkdir()
        target = source
        path = raw / "demo.csv"
    try:
        path.symlink_to(target, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError):
        pytest.skip("Filesystem does not permit symbolic links")
    if link == "manifest":
        with pytest.raises(DatasetError):
            load_manifest(root)
    else:
        store = DatasetStore(cfg)
        with pytest.raises(DatasetError):
            store.load("demo")
        with pytest.raises(DatasetError):
            store.prepare("demo", source)
    assert path.is_symlink()
