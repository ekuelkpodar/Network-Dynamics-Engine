"""The dataset store: versions, dedup, prefixes, metadata, tampering and path safety."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from usde.datasets import DatasetStore, TamperedError, UnknownDataset, slugify
from usde.ingestion import IngestionError

CSV_1 = b"time,x\n0,1.0\n1,2.0\n2,4.0\n"
CSV_2 = b"time,x\n0,1.0\n1,2.5\n2,4.5\n"


def test_import_load_and_preview(tmp_path: Path) -> None:
    store = DatasetStore(tmp_path)
    ds, v = store.import_bytes(CSV_1, "Growth Data.csv", units={"x": "m"})
    assert ds.id == "growth-data"
    assert v.format == "csv" and v.size_bytes == len(CSV_1) and len(v.version) == 64
    assert v.data_schema.kind == "time-series"
    assert (tmp_path / "datasets" / "growth-data.json").exists()
    assert (tmp_path / "blobs" / v.version).read_bytes() == CSV_1
    loaded = store.load("growth-data")
    assert loaded.frame is not None and loaded.frame["x"].tolist() == [1.0, 2.0, 4.0]
    prev = store.preview("growth-data", n=2)
    assert prev["columns"] == ["time", "x"] and prev["rows"] == [[0, 1.0], [1, 2.0]]
    json.dumps(prev)  # JSON-safe
    assert [d.id for d in store.list()] == ["growth-data"]
    assert store.get("growth-data").units == {"x": "m"}


def test_bad_data_is_never_stored(tmp_path: Path) -> None:
    store = DatasetStore(tmp_path)
    with pytest.raises(IngestionError):
        store.import_bytes(b"\x80\x04junk", "x.csv")
    assert store.list() == []
    assert not (tmp_path / "blobs").exists() or not any((tmp_path / "blobs").iterdir())


def test_dedup_and_new_versions(tmp_path: Path) -> None:
    store = DatasetStore(tmp_path)
    _, v1 = store.import_bytes(CSV_1, "a.csv", dataset_id="series")
    ds, v1b = store.import_bytes(CSV_1, "renamed.csv", dataset_id="series")
    assert v1b.version == v1.version and len(ds.versions) == 1
    ds, v2 = store.import_bytes(CSV_2, "a.csv", dataset_id="series")
    assert len(ds.versions) == 2 and v2.version != v1.version
    assert store.resolve_version("series", None).version == v2.version
    assert len(list((tmp_path / "blobs").iterdir())) == 2


def test_version_prefix(tmp_path: Path) -> None:
    store = DatasetStore(tmp_path)
    _, v = store.import_bytes(CSV_1, "a.csv", dataset_id="series")
    assert store.resolve_version("series", v.version[:6]).version == v.version
    assert store.ref("series", v.version[:8]).version == v.version
    with pytest.raises(ValueError, match="invalid version"):
        store.resolve_version("series", v.version[:5])
    with pytest.raises(UnknownDataset):
        store.resolve_version("series", "f" * 64 if not v.version.startswith("f") else "0" * 64)


def test_ambiguous_prefix(tmp_path: Path) -> None:
    store = DatasetStore(tmp_path)
    ds, v = store.import_bytes(CSV_1, "a.csv", dataset_id="series")
    clone = v.model_copy(update={"version": v.version[:10] + "0" * 54})
    ds.versions.append(clone)
    (tmp_path / "datasets" / "series.json").write_text(ds.model_dump_json())
    with pytest.raises(ValueError, match="ambiguous"):
        store.resolve_version("series", v.version[:8])


def test_metadata_update_adds_no_version(tmp_path: Path) -> None:
    store = DatasetStore(tmp_path)
    store.import_bytes(CSV_1, "a.csv", dataset_id="series")
    ds = store.set_metadata("series", units={"x": "kg"}, provenance={"source": "lab"},
                            description="growth")
    assert ds.units == {"x": "kg"} and ds.provenance == {"source": "lab"}
    again = store.get("series")
    assert len(again.versions) == 1 and again.description == "growth"


def test_tampered_blob_detected(tmp_path: Path) -> None:
    store = DatasetStore(tmp_path)
    _, v = store.import_bytes(CSV_1, "a.csv", dataset_id="series")
    (tmp_path / "blobs" / v.version).write_bytes(CSV_1.replace(b"4.0", b"9.0"))
    with pytest.raises(TamperedError):
        store.read_bytes("series", v.version)
    with pytest.raises(TamperedError):
        store.load("series")


@pytest.mark.parametrize("bad", ["../x", "a/b", "..", "/etc/passwd", "A-B", "x"])
def test_path_traversal_ids_refused(tmp_path: Path, bad: str) -> None:
    store = DatasetStore(tmp_path)
    with pytest.raises(ValueError):
        store.get(bad)
    with pytest.raises(ValueError):
        store.import_bytes(CSV_1, "a.csv", dataset_id=bad)
    with pytest.raises(ValueError):
        store.set_metadata(bad, description="x")


def test_bad_versions_refused(tmp_path: Path) -> None:
    store = DatasetStore(tmp_path)
    store.import_bytes(CSV_1, "a.csv", dataset_id="series")
    for bad in ["../../etc", "ABCDEF", "abc/def", "zzzzzz"]:
        with pytest.raises(ValueError):
            store.read_bytes("series", bad)


def test_network_preview(tmp_path: Path) -> None:
    store = DatasetStore(tmp_path)
    store.import_bytes(b"a b\nb c\nc a\n", "tri.edgelist")
    prev = store.preview("tri", n=10)
    assert prev["kind"] == "network" and prev["n_nodes"] == 3 and prev["n_edges"] == 3
    assert len(prev["edges"]) == 3
    assert slugify("tri") == "tri"
