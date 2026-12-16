"""Every supported format reads, from small files built in the test."""

from __future__ import annotations

import io
import json

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from usde.ingestion import IngestionError, detect_format, read
from usde.schemas import ReaderConfig

FRAME = pd.DataFrame({"x": [1.5, 2.0, 3.25, 4.0], "n": [1, 2, 3, 5], "label": ["a", "b", "a", "b"]})


def _check_table(loaded, kind: str = "table") -> None:
    assert loaded.kind == kind
    assert loaded.frame is not None
    assert list(loaded.frame.columns) == ["x", "n", "label"]
    assert loaded.frame["x"].tolist() == [1.5, 2.0, 3.25, 4.0]
    dtypes = {v.name: v.dtype for v in loaded.schema.variables}
    assert dtypes == {"x": "numeric", "n": "integer", "label": "categorical"}
    assert loaded.schema.n_rows == 4


def test_csv() -> None:
    _check_table(read(FRAME.to_csv(index=False).encode(), "d.csv", ReaderConfig()))


def test_tsv() -> None:
    _check_table(read(FRAME.to_csv(index=False, sep="\t").encode(), "d.tsv", ReaderConfig()))


def test_json_records_and_columns() -> None:
    records = json.dumps(FRAME.to_dict(orient="records")).encode()
    columns = json.dumps(FRAME.to_dict(orient="list")).encode()
    _check_table(read(records, "d.json", ReaderConfig()))
    _check_table(read(columns, "d.json", ReaderConfig()))


def test_jsonl() -> None:
    data = "\n".join(json.dumps(r) for r in FRAME.to_dict(orient="records")).encode()
    _check_table(read(data, "d.jsonl", ReaderConfig()))


def test_xlsx() -> None:
    buf = io.BytesIO()
    FRAME.to_excel(buf, index=False, engine="openpyxl")
    _check_table(read(buf.getvalue(), "d.xlsx", ReaderConfig()))


def test_parquet() -> None:
    pytest.importorskip("pyarrow")
    buf = io.BytesIO()
    FRAME.to_parquet(buf)
    _check_table(read(buf.getvalue(), "d.parquet", ReaderConfig()))


def test_npy_2d_becomes_table_and_3d_stays_array() -> None:
    buf = io.BytesIO()
    np.save(buf, np.arange(6.0).reshape(3, 2))
    loaded = read(buf.getvalue(), "a.npy", ReaderConfig())
    assert loaded.kind == "table"
    assert loaded.frame is not None and list(loaded.frame.columns) == ["x0", "x1"]
    buf = io.BytesIO()
    np.save(buf, np.zeros((2, 2, 2), dtype=np.int32))
    arr = read(buf.getvalue(), "a.npy", ReaderConfig())
    assert arr.kind == "array"
    assert arr.array is not None and arr.array.shape == (2, 2, 2)


def test_npz_picks_named_array() -> None:
    buf = io.BytesIO()
    np.savez_compressed(buf, a=np.arange(4.0), b=np.ones((3, 2)))
    first = read(buf.getvalue(), "a.npz", ReaderConfig())
    assert first.kind == "array" and first.array is not None and first.array.shape == (4,)
    second = read(buf.getvalue(), "a.npz", ReaderConfig(array_name="b"))
    assert second.kind == "table"
    with pytest.raises(IngestionError, match="no array"):
        read(buf.getvalue(), "a.npz", ReaderConfig(array_name="zz"))


def test_edgelist_whitespace_comma_comments_and_self_loops() -> None:
    data = b"# a comment\nalice bob 2.0\nbob carol 1.5\ncarol carol 1\n"
    g = read(data, "g.edgelist", ReaderConfig())
    assert g.kind == "network" and g.graph is not None
    assert g.node_labels == ["alice", "bob", "carol"]
    assert g.schema.n_nodes == 3 and g.schema.n_edges == 2 and g.schema.directed is False
    assert any("1 self-loop dropped" in n for n in g.schema.notes)
    assert g.graph.weights is not None
    d = read(b"1,2\n2,3\n3,1\n", "g.edges", ReaderConfig(directed=True))
    assert d.schema.directed is True and d.schema.n_edges == 3


def test_edgelist_mixed_weights_refused() -> None:
    with pytest.raises(IngestionError, match="weight"):
        read(b"a b 1\nb c\n", "g.edgelist", ReaderConfig())


def _graph() -> nx.Graph:
    g = nx.Graph()
    g.add_edge("u", "v", weight=2.0)
    g.add_edge("v", "w", weight=1.0)
    g.add_edge("w", "w", weight=1.0)
    return g


@pytest.mark.parametrize("fmt", ["graphml", "gexf", "gml"])
def test_networkx_formats(fmt: str) -> None:
    buf = io.BytesIO()
    {"graphml": nx.write_graphml, "gexf": nx.write_gexf, "gml": nx.write_gml}[fmt](_graph(), buf)
    loaded = read(buf.getvalue(), f"g.{fmt}", ReaderConfig())
    assert loaded.kind == "network"
    assert loaded.node_labels == ["u", "v", "w"]
    assert loaded.schema.n_nodes == 3 and loaded.schema.n_edges == 2
    assert any("self-loop" in n for n in loaded.schema.notes)


def test_time_detection_rules() -> None:
    by_name = read(b"Time,y\n0,1\n1,2\n2,3\n", "a.csv", ReaderConfig())
    assert by_name.kind == "time-series" and by_name.schema.time_column == "Time"
    dates = read(b"when,y\n2024-01-01,1\n2024-01-02,2\n2024-01-05,3\n", "a.csv", ReaderConfig())
    assert dates.schema.time_column == "when"
    assert dates.frame is not None and pd.api.types.is_datetime64_any_dtype(dates.frame["when"])
    like = read(b"time_s,y\n0.0,1\n0.5,2\n1.5,3\n", "a.csv", ReaderConfig())
    assert like.schema.time_column == "time_s"
    off = read(b"time,y\n0,1\n1,2\n", "a.csv", ReaderConfig(no_time_column=True))
    assert off.kind == "table" and off.schema.time_column is None
    given = read(b"a,b\n3,1\n1,2\n", "a.csv", ReaderConfig(time_column="b"))
    assert given.schema.time_column == "b"
    plain = read(b"a,b\n3,1\n1,2\n", "a.csv", ReaderConfig())
    assert plain.kind == "table"
    words = read(b"month,y\nMarch,1\nApril,2\n", "a.csv", ReaderConfig())
    assert words.kind == "table"


def test_detect_format_by_name_and_content() -> None:
    assert detect_format("x.CSV", b"a,b") == "csv"
    assert detect_format("noext", b'[{"a": 1}]') == "json"
    with pytest.raises(IngestionError, match="not one USDE reads"):
        detect_format("x.sas7bdat", b"abc")
