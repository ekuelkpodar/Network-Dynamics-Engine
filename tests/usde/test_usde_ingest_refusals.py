"""Refusals: pickles, archives, object arrays, zip bombs, XML entities, limits."""

from __future__ import annotations

import io
import pickle
import zipfile

import numpy as np
import pytest

from usde.ingestion import IngestionError, read
from usde.ingestion import readers as readers_mod
from usde.schemas import ReaderConfig


def test_pickle_bytes_refused_whatever_the_name() -> None:
    data = pickle.dumps({"a": [1, 2, 3]})
    with pytest.raises(IngestionError, match="pickle"):
        read(data, "innocent.csv", ReaderConfig())
    with pytest.raises(IngestionError, match="pickle"):
        read(data, "x.json", ReaderConfig(format="json"))


@pytest.mark.parametrize("name", ["model.pkl", "x.pickle", "m.joblib"])
def test_pickle_names_refused(name: str) -> None:
    with pytest.raises(IngestionError, match="pickle"):
        read(b"a,b\n1,2\n", name, ReaderConfig())


def _zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for k, v in members.items():
            zf.writestr(k, v)
    return buf.getvalue()


def test_archives_refused() -> None:
    data = _zip({"a.csv": b"a,b\n1,2\n"})
    with pytest.raises(IngestionError, match="archive"):
        read(data, "data.zip", ReaderConfig())
    with pytest.raises(IngestionError, match="zip archive"):
        read(data, "data.csv", ReaderConfig())  # zip content under a csv name
    with pytest.raises(IngestionError, match="archive"):
        read(b"\x1f\x8b\x08\x00rest", "data.tar.gz", ReaderConfig())


def test_npz_with_object_array_refused() -> None:
    buf = io.BytesIO()
    np.savez(buf, a=np.array([{"x": 1}, None], dtype=object))
    with pytest.raises(IngestionError, match="pickle"):
        read(buf.getvalue(), "a.npz", ReaderConfig())


def test_npy_with_object_array_refused() -> None:
    buf = io.BytesIO()
    np.save(buf, np.array(["a", 1], dtype=object), allow_pickle=True)
    with pytest.raises(IngestionError, match="pickle"):
        read(buf.getvalue(), "a.npy", ReaderConfig())


def test_zip_bomb_refused_before_decompression(monkeypatch: pytest.MonkeyPatch) -> None:
    bomb = _zip({"xl/worksheets/sheet1.xml": b"\x00" * (20 * 1024 * 1024)})
    assert len(bomb) < 100_000
    opened: list[str] = []
    real_open = zipfile.ZipFile.open

    def spy(self: zipfile.ZipFile, name: object, *args: object, **kwargs: object) -> object:
        opened.append(str(name))
        return real_open(self, name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(zipfile.ZipFile, "open", spy)
    with pytest.raises(IngestionError, match="decompression bomb"):
        read(bomb, "book.xlsx", ReaderConfig())
    assert opened == []  # no member was decompressed


def test_zip_total_size_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(readers_mod, "MAX_UNCOMPRESSED", 1000)
    data = _zip({"a": bytes(range(256)) * 4, "b": bytes(range(256)) * 4})
    with pytest.raises(IngestionError, match="expand to"):
        read(data, "book.xlsx", ReaderConfig())


GRAPHML_ENTITY = b"""<?xml version="1.0"?>
<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;&lol;&lol;">]>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"><graph edgedefault="undirected">
<node id="&lol2;"/></graph></graphml>"""

GRAPHML_EXTERNAL = b"""<?xml version="1.0"?>
<!DOCTYPE graphml SYSTEM "file:///etc/passwd">
<graphml xmlns="http://graphml.graphdrawing.org/xmlns"><graph edgedefault="undirected">
<node id="a"/></graph></graphml>"""


def test_xml_entities_and_external_dtd_refused() -> None:
    with pytest.raises(IngestionError, match="ENTITY"):
        read(GRAPHML_ENTITY, "g.graphml", ReaderConfig())
    with pytest.raises(IngestionError, match="external DTD"):
        read(GRAPHML_EXTERNAL, "g.graphml", ReaderConfig())
    with pytest.raises(IngestionError, match="ENTITY"):
        read(GRAPHML_ENTITY.replace(b"graphml", b"gexf"), "g.gexf", ReaderConfig())


def test_row_column_and_byte_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(readers_mod, "MAX_ROWS", 3)
    with pytest.raises(IngestionError, match="rows"):
        read(b"a\n1\n2\n3\n4\n", "a.csv", ReaderConfig())
    monkeypatch.setattr(readers_mod, "MAX_COLUMNS", 2)
    with pytest.raises(IngestionError, match="columns"):
        read(b"a,b,c\n1,2,3\n", "a.csv", ReaderConfig())
    monkeypatch.setattr(readers_mod, "MAX_NODES", 2)
    with pytest.raises(IngestionError, match="nodes"):
        read(b"a b\nb c\n", "g.edgelist", ReaderConfig())
    monkeypatch.setattr(readers_mod, "MAX_BYTES", 4)
    with pytest.raises(IngestionError, match="bytes"):
        read(b"a,b\n1,2\n", "a.csv", ReaderConfig())


def test_unsupported_formats_refused() -> None:
    with pytest.raises(IngestionError, match="not supported"):
        read(b"\xd0\xcf\x11\xe0", "old.xls", ReaderConfig())
    with pytest.raises(IngestionError, match="unknown format"):
        read(b"a,b", "a.csv", ReaderConfig(format="hdf5"))
