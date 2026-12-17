"""Documents to network (WP-S6 part A): reading, entities, co-occurrence counts, provenance, refusals."""

from __future__ import annotations

import base64
import io
import json
import zipfile
from pathlib import Path

import pytest

from usde.datasets import DatasetStore
from usde.ingestion import documents as D
from usde.ingestion.documents import (
    DocumentError,
    extract,
    import_extraction,
    read_document,
    split_sentences,
)

TERMS = ["Alice", "Bob", "Carol", "Dave", "Acme Corporation", "Paris"]
# by construction, with window 1: Alice-Bob in sentences 1 and 4, Bob-Paris in 1, Bob-Carol in 2,
# Alice-Carol and Alice-Acme Corporation and Carol-Acme Corporation in 3; Dave alone in 5
TXT = (b"Alice met Bob in Paris. Bob later wrote to Carol.\n\n"
       b"Carol and Alice founded Acme Corporation. Bob joined Alice there. Dave stayed home.\n")


def _pdf(pages: list[str]) -> bytes:
    """A minimal PDF with one line of Helvetica text per page ('' for a page without text)."""
    objs: list[bytes] = [b"<< /Type /Catalog /Pages 2 0 R >>", b""]
    kids = []
    for text in pages:
        content = (f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET" if text else "0 0 m 10 10 l S").encode()
        objs.append(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
        cid = len(objs)
        objs.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents %d 0 R "
                    b"/Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
                    % cid)
        kids.append(len(objs))
    objs[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (b" ".join(b"%d 0 R" % k for k in kids), len(kids))
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % i + body + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1))
    for off in offsets:
        out.write(b"%010d 00000 n \n" % off)
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref))
    return out.getvalue()


def _docx(paragraphs: list[str], table: list[list[str]] | None = None) -> bytes:
    docx = pytest.importorskip("docx")
    doc = docx.Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table:
        t = doc.add_table(rows=len(table), cols=len(table[0]))
        for i, row in enumerate(table):
            for j, cell in enumerate(row):
                t.cell(i, j).text = cell
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _edges(ext: D.Extraction) -> dict[frozenset[str], int]:
    return {frozenset((e["source"], e["target"])): e["weight"] for e in ext.edges}


def test_usde_documents_counts_by_construction_and_window() -> None:
    ext = extract([("a.txt", TXT)], method="terms", terms=TERMS)
    assert _edges(ext) == {frozenset(p): w for p, w in [
        (("Alice", "Bob"), 2), (("Bob", "Paris"), 1), (("Alice", "Paris"), 1), (("Bob", "Carol"), 1),
        (("Alice", "Carol"), 1), (("Alice", "Acme Corporation"), 1), (("Carol", "Acme Corporation"), 1)]}
    assert ext.isolated == ["Dave"] and ext.n_nodes == 5
    codes = {w.code for w in ext.warnings}
    assert {"few-sentences", "isolated-entities"} <= codes and "heuristic-entities" not in codes
    # window 2: adjacent sentences of one paragraph also count; paragraphs never join
    w2 = _edges(extract([("a.txt", TXT)], method="terms", terms=TERMS, window=2))
    assert w2[frozenset(("Alice", "Bob"))] == 2 + 1 + 1  # +1 from (s1, s2) and +1 from (s3, s4)
    assert w2[frozenset(("Bob", "Dave"))] == 1 and w2[frozenset(("Carol", "Paris"))] == 1
    assert frozenset(("Carol", "Dave")) not in w2  # sentences 2 and 5 are in different paragraphs
    # min_weight drops weak links
    assert set(_edges(extract([("a.txt", TXT)], method="terms", terms=TERMS, min_weight=2))) == {
        frozenset(("Alice", "Bob"))}


def test_usde_documents_provenance_metadata_and_determinism() -> None:
    a = extract([("a.txt", TXT)], method="terms", terms=TERMS)
    b = extract([("a.txt", TXT)], method="terms", terms=TERMS)
    assert a.edges == b.edges and a.nodes == b.nodes
    ab = next(e for e in a.edges if {e["source"], e["target"]} == {"Alice", "Bob"})
    assert ab["evidence_status"] == "extracted"
    assert [(p["file"], p["where"], p["sentences"]) for p in ab["provenance"]] == [
        ("a.txt", "paragraph 1", [1]), ("a.txt", "paragraph 2", [2])]
    assert ab["provenance"][0]["text"] == "Alice met Bob in Paris."
    rec = a.as_dict()
    assert rec["evidence_status"] == "extracted" and rec["seed"] is None and rec["null_model"].startswith("none")
    assert rec["assumptions"] and "co-occurrence" in rec["method"]
    assert rec["files"][0]["sha256"] and rec["files"][0]["sentences"] == 5
    # terms match case-insensitively on word boundaries, longest first; the given spelling is the label
    m = D.TermMatcher(["new york", "New York City", "York"])
    assert m("We flew from NEW YORK CITY to york, not Yorkshire.") == ["New York City", "York"]


def test_usde_documents_markdown_and_capitalised() -> None:
    md = (b"# Heading Words\n\nIn London, **Alice** spoke with [Dave](http://example.org/Eve). Dave thanked "
          b"Alice.\n\n```\nBob = Carol\n```\n")
    ext = extract([("b.md", md)], method="capitalised")
    assert _edges(ext) == {frozenset(("London", "Alice")): 1, frozenset(("Alice", "Dave")): 1,
                           frozenset(("London", "Dave")): 1}  # "Dave thanked Alice": Dave starts the sentence
    labels = {n["label"] for n in ext.nodes}
    assert not labels & {"Bob", "Carol", "Eve", "In", "Heading"}  # code, link targets, sentence starts
    assert "heuristic-entities" in {w.code for w in ext.warnings}
    assert D.capitalised("The Bank of England met Mary Shelley.") == ["Bank of England", "Mary Shelley"]
    assert split_sentences('He said "Go." Then Ann left! Why? 3 days.') == ['He said "Go."', "Then Ann left!",
                                                                         "Why?", "3 days."]


def test_usde_documents_pdf_and_docx() -> None:
    pytest.importorskip("pypdf")
    pdf = _pdf(["Alice met Bob in Paris.", "", "Carol met Dave."])
    segs, info = read_document(pdf, "r.pdf")
    assert [(s.locator, s.text) for s in segs] == [("page 1", "Alice met Bob in Paris."), ("page 3", "Carol met Dave.")]
    assert info.pages == 3 and info.empty_pages == [2]
    ext = extract([("r.pdf", pdf)], method="terms", terms=TERMS)
    assert "scanned-pdf" in {w.code for w in ext.warnings}
    assert frozenset(("Carol", "Dave")) in _edges(ext)
    doc = _docx(["Alice met Bob.", "", "Carol met Alice."], table=[["Dave", "Bob"], ["x", "y"]])
    segs, _ = read_document(doc, "w.docx")
    assert [s.locator for s in segs] == ["paragraph 1", "paragraph 3", "table 1 row 1", "table 1 row 2"]
    ext = extract([("w.docx", doc), ("a.txt", TXT)], method="terms", terms=TERMS)
    assert _edges(ext)[frozenset(("Alice", "Bob"))] == 3 and frozenset(("Dave", "Bob")) in _edges(ext)
    assert {f["kind"] for f in ext.files} == {"docx", "text"}


def test_usde_documents_refusals() -> None:
    def refused(match: str, files: list[tuple[str, bytes]], **kw: object) -> None:
        with pytest.raises(DocumentError, match=match):
            extract(files, **{"method": "terms", "terms": TERMS, **kw})  # type: ignore[arg-type]

    refused("no documents", [])
    refused("documents must be", [("x.exe", b"MZ")])
    refused("documents must be", [("x.html", b"<p>Alice</p>")])
    refused("binary content", [("x.txt", b"Alice\x00Bob")])
    refused("no text", [("x.txt", b"   \n\n ")])
    refused("no entities", [("x.txt", b"Nothing to see here.")])
    refused("no two entities", [("x.txt", b"Alice was here. Bob was there.")])
    refused("non-empty term list", [("a.txt", TXT)], terms=[])
    refused("window", [("a.txt", TXT)], window=0)
    refused("same file name", [("a.txt", TXT), ("a.txt", TXT)])
    refused("unknown entity method", [("a.txt", TXT)], method="magic")
    refused("llm' is unavailable: LLM extraction is off", [("a.txt", TXT)], method="llm")
    refused("limit 200", [(f"{i}.txt", TXT) for i in range(201)])
    refused("not a PDF", [("x.pdf", b"hello")])
    refused("not a readable PDF", [("x.pdf", b"%PDF-1.4\ngarbage")])
    refused("not a valid zip", [("x.docx", b"PK not really")])
    # macros, and a member that expands like a decompression bomb
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", "<w/>")
        z.writestr("word/vbaProject.bin", "x")
    refused("macros", [("m.docx", buf.getvalue())])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", "a" * 5_000_000)
    refused("decompression bomb", [("b.docx", buf.getvalue())])
    assert not D.LLMExtractor().available()[0]


def test_usde_documents_spacy_unavailable_without_a_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    ok, why = D.spacy_available("no_such_pipeline_xyz")
    assert not ok and ("not installed" in why)
    assert not D.spacy_available("../evil")[0]
    with pytest.raises(DocumentError, match="method 'spacy' is unavailable"):
        extract([("a.txt", TXT)], method="spacy", spacy_model="no_such_pipeline_xyz")


def test_usde_documents_unavailable_without_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real = builtins.__import__

    def no_extra(name: str, *a: object, **k: object) -> object:
        if name in ("pypdf", "docx") or name.startswith("pypdf."):
            raise ImportError(f"No module named {name!r}")
        return real(name, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", no_extra)
    with pytest.raises(DocumentError, match="optional extra 'documents'"):
        read_document(_pdf(["Alice met Bob."]), "r.pdf")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", "<w/>")
    with pytest.raises(DocumentError, match="optional extra 'documents'"):
        read_document(buf.getvalue(), "w.docx")
    assert extract([("a.txt", TXT)], method="terms", terms=TERMS).edges  # text needs nothing extra


def test_usde_documents_dataset_cli_and_api(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from usde.cli import app

    store = DatasetStore(tmp_path / "datasets")
    ext = extract([("a.txt", TXT)], method="terms", terms=TERMS)
    ds, ver = import_extraction(store, tmp_path, ext, name="My notes")
    assert ds.provenance["evidence_status"] == "extracted"
    loaded = store.load(ds.id)
    assert loaded.kind == "network" and loaded.graph is not None
    assert loaded.graph.n_nodes == 5 and loaded.graph.n_edges == 7 and loaded.graph.weights is not None
    assert D.load_extraction(tmp_path, ver.version)["edges"] == json.loads(json.dumps(ext.as_dict()))["edges"]
    assert D.load_extraction(tmp_path, "../x") is None

    (tmp_path / "a.txt").write_bytes(TXT)
    (tmp_path / "terms.txt").write_text("# people\nAlice\nBob\nCarol\n")
    runner = CliRunner()
    res = runner.invoke(app, ["dataset", "from-documents", str(tmp_path / "a.txt"), "--terms-file",
                              str(tmp_path / "terms.txt"), "--term", "Paris", "--data-dir", str(tmp_path / "cli")])
    assert res.exit_code == 0, res.output
    assert "network of 4 entities and 5 links" in res.output and "evidence: extracted" in res.output
    dsid = res.output.split()[0]
    res = runner.invoke(app, ["dataset", "extraction", dsid, "--data-dir", str(tmp_path / "cli")])
    assert res.exit_code == 0 and "Alice -- Bob  weight 2" in res.output, res.output
    res = runner.invoke(app, ["dataset", "from-documents", str(tmp_path / "a.txt"), "--entities", "llm",
                              "--data-dir", str(tmp_path / "cli")])
    assert res.exit_code == 1 and "not built" in res.output

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from unde.api import create_app

    client = TestClient(create_app(data_dir=tmp_path / "api"))
    body = {"files": [{"name": "a.txt", "content_base64": base64.b64encode(TXT).decode()}],
            "terms": TERMS, "name": "notes"}
    r = client.post("/api/usde/datasets/from-documents", content=json.dumps(body))
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["extraction"]["n_entities"] == 5 and out["extraction"]["n_links"] == 7
    assert out["extraction"]["evidence_status"] == "extracted"
    dsid = out["dataset"]["id"]
    rec = client.get(f"/api/usde/datasets/{dsid}/extraction").json()
    assert rec["edges"][0]["provenance"]
    assert client.get(f"/api/usde/datasets/{dsid}/fingerprint").status_code == 200
    bad = {**body, "files": [{"name": "a.txt", "content_base64": "%%%"}]}
    assert client.post("/api/usde/datasets/from-documents", content=json.dumps(bad)).status_code == 422
    assert client.post("/api/usde/datasets/from-documents",
                       content=json.dumps({**body, "method": "llm"})).status_code == 422
    other = client.post("/api/usde/datasets", params={"filename": "e.edgelist"}, content=b"a b\nb c\n").json()
    assert client.get(f"/api/usde/datasets/{other['dataset']['id']}/extraction").status_code == 404


def test_usde_documents_never_import_the_synthetic_factory() -> None:
    import ast

    import usde

    path = Path(usde.__file__).parent / "ingestion" / "documents.py"
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            mods = [node.module or ""] + [a.name for a in node.names]
        elif isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        else:
            continue
        assert not any("synthetic" in m or "manifest" in m for m in mods), mods
