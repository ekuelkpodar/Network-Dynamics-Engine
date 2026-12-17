"""Documents to network: entities that appear together in text become linked nodes.

Files (``.txt``, ``.md``, ``.pdf``, ``.docx``) are read as data only: no macros, no
links or relationships followed, nothing executed. Each file is split into segments
(paragraphs, or pages of a PDF) and each segment into sentences. Entities are found in
every sentence by one of three stated methods:

* ``terms``: a list the user gives, matched case-insensitively on word boundaries;
* ``capitalised``: runs of capitalised words that do not start a sentence (a crude
  heuristic, flagged ``heuristic-entities``);
* ``spacy``: spaCy named entities, from an installed trained pipeline (optional extra
  ``documents-nlp``; usde never downloads a pipeline).

Two entities are linked when they appear within ``window`` sentences of each other in
the same segment. An edge's weight is the number of unordered sentence pairs (i, j),
with |i - j| < window, in which one sentence names one entity and the other names the
other (for ``window = 1``: the number of sentences that name both). Every edge has
``evidence_status = "extracted"`` and keeps where it came from. Co-occurrence is not a
relation: the network says which names appear together, not how the things they name
interact.

Optional LLM extraction is an interface only (:class:`LLMExtractor`); it is off and
reports itself unavailable. Nothing from a document is ever executed.
"""

from __future__ import annotations

import hashlib
import io
import re
import time
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Literal

from ..schemas import DiscoveryWarning
from .readers import IngestionError, _decode, check_zip

EntityMethod = Literal["terms", "capitalised", "spacy", "llm"]
METHODS: tuple[str, ...] = ("terms", "capitalised", "spacy", "llm")
EXTENSIONS: dict[str, str] = {".txt": "text", ".text": "text", ".md": "markdown", ".markdown": "markdown",
                              ".pdf": "pdf", ".docx": "docx"}
#: most files in one extraction
MAX_FILES = 200
#: most bytes in all files together
MAX_TOTAL_BYTES = 50 * 1024 * 1024
#: most PDF pages in one file
MAX_PAGES = 2000
#: most terms in a term list
MAX_TERMS = 5000
#: fewer sentences than this in all files: warning few-sentences
FEW_SENTENCES = 20
#: occurrences kept per edge as provenance (all are counted)
MAX_PROVENANCE = 20
SPACY_LABELS = ("PERSON", "ORG", "GPE", "LOC", "NORP", "FAC", "PRODUCT", "EVENT", "WORK_OF_ART", "LAW")
DEFAULT_SPACY_MODEL = "en_core_web_sm"
ASSUMPTIONS = [
    "co-occurrence is not a relation: an edge says two names appear within the window, not how the things they "
    "name interact",
    "entities are merged by their normalised text only (case and white space): different spellings stay apart and "
    "different things with the same name are merged",
    "links are only counted within one segment (a paragraph, or a page of a PDF)",
    "the text is what the file's text layer holds; scanned pages without one are empty (no OCR)",
]
_CAP_CONNECT = r"(?:of|the|and|de|del|der|van|von|da|di|la|le|du|bin|al)"
_CAP_WORD = r"[A-Z][\w'’\-]*"
_CAP_RUN = re.compile(rf"{_CAP_WORD}(?:\s+(?:{_CAP_CONNECT}\s+)?{_CAP_WORD})*")
#: capitalised single words that are almost never entities
_CAP_STOP = frozenset("""I A An The This That These Those It Its We Our You Your He She They Their His Her
There Here When Where What Which Who Whom Why How If In On At By For From To Of And But Or Not No Yes As
Also However Then Thus So After Before During While Since Because Although Some Many Most All Each Every
Figure Table Section Chapter Page Fig Note See Mr Mrs Ms Dr""".split())
_SENTENCE_END = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+(?=[\"'(\[]?[A-Z0-9])")


class DocumentError(IngestionError):
    """A document or an extraction request that cannot be used, with the reason."""


@dataclass(frozen=True)
class Segment:
    file: str
    #: "paragraph 3", "page 2"
    locator: str
    text: str


@dataclass
class FileInfo:
    name: str
    kind: str
    sha256: str
    size_bytes: int
    segments: int = 0
    sentences: int = 0
    pages: int | None = None
    empty_pages: list[int] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "sha256": self.sha256, "size_bytes": self.size_bytes,
                "segments": self.segments, "sentences": self.sentences, "pages": self.pages,
                "empty_pages": list(self.empty_pages)}


@dataclass
class Extraction:
    """The network extracted from documents, with how and from what it was made."""

    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    isolated: list[str]
    files: list[dict[str, Any]]
    warnings: list[DiscoveryWarning]
    settings: dict[str, Any]
    method: str
    assumptions: list[str]
    seconds: float

    @property
    def n_nodes(self) -> int:
        return len({e["source"] for e in self.edges} | {e["target"] for e in self.edges})

    def edgelist(self) -> bytes:
        """The linked entities as a tab-separated, weighted edge list (no header)."""
        return "".join(f"{e['source']}\t{e['target']}\t{e['weight']:g}\n" for e in self.edges).encode("utf-8")

    def as_dict(self) -> dict[str, Any]:
        return {"evidence_status": "extracted", "method": self.method, "seed": None,
                "null_model": "none: counts of co-occurrence, not tested against a null model",
                "assumptions": list(self.assumptions), "settings": dict(self.settings),
                "files": list(self.files), "nodes": list(self.nodes), "edges": list(self.edges),
                "isolated_entities": list(self.isolated),
                "warnings": [w.model_dump(mode="json") for w in self.warnings], "seconds": self.seconds}


# ------------------------------------------------------------------ reading

def _kind(filename: str) -> str:
    low = filename.lower()
    ext = low[low.rfind("."):] if "." in low else ""
    kind = EXTENSIONS.get(ext)
    if kind is None:
        raise DocumentError(f"refused {filename!r}: documents must be {', '.join(sorted(EXTENSIONS))} "
                            f"(got {ext or 'no extension'})")
    return kind


def _paragraphs(text: str, file: str) -> list[Segment]:
    out = []
    for k, block in enumerate(re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n")), 1):
        block = " ".join(block.split())
        if block:
            out.append(Segment(file, f"paragraph {k}", block))
    return out


def _strip_markdown(text: str) -> str:
    text = re.sub(r"```.*?```", "\n\n", text, flags=re.S)  # code blocks are not prose
    text = re.sub(r"`[^`\n]*`", " ", text)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)  # images: keep the alt text
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # links: keep the text, drop the target
    text = re.sub(r"<[^>\n]*>", " ", text)  # inline HTML tags
    text = re.sub(r"^\s{0,3}(#{1,6}|>|[-*+]|\d+[.)])\s+", "", text, flags=re.M)
    text = re.sub(r"^\s*([-*_]\s*){3,}$", "", text, flags=re.M)
    text = re.sub(r"(\*\*|__|\*|_|~~)(?=\S)(.+?)(?<=\S)\1", r"\2", text)
    return text


def _read_pdf(data: bytes, info: FileInfo) -> list[Segment]:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError as e:
        raise DocumentError(f"cannot read {info.name!r}: PDF reading needs the optional extra 'documents' "
                            f"(pypdf), which is not installed ({e})") from e
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted:
            raise DocumentError(f"refused {info.name!r}: the PDF is encrypted")
        n = len(reader.pages)
    except DocumentError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError, OSError) as e:
        raise DocumentError(f"cannot read {info.name!r}: not a readable PDF ({e})") from e
    if n > MAX_PAGES:
        raise DocumentError(f"refused {info.name!r}: {n} pages (limit {MAX_PAGES})")
    info.pages = n
    out = []
    for k in range(n):
        try:
            text = reader.pages[k].extract_text() or ""
        except Exception as e:
            raise DocumentError(f"cannot read {info.name!r}: page {k + 1} could not be read ({e})") from e
        text = " ".join(text.split())
        if text:
            out.append(Segment(info.name, f"page {k + 1}", text))
        else:
            info.empty_pages.append(k + 1)
    return out


def _read_docx(data: bytes, info: FileInfo) -> list[Segment]:
    try:
        check_zip(data, info.name)
    except IngestionError as e:
        raise DocumentError(str(e)) from e
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = set(zf.namelist())
    if "word/document.xml" not in names:
        raise DocumentError(f"cannot read {info.name!r}: not a Word document (no word/document.xml)")
    if any(n.lower().endswith("vbaproject.bin") for n in names):
        raise DocumentError(f"refused {info.name!r}: the document contains macros")
    try:
        import docx
    except ImportError as e:
        raise DocumentError(f"cannot read {info.name!r}: Word reading needs the optional extra 'documents' "
                            f"(python-docx), which is not installed ({e})") from e
    try:
        doc = docx.Document(io.BytesIO(data))
    except Exception as e:
        raise DocumentError(f"cannot read {info.name!r}: not a readable Word document ({e})") from e
    out = []
    k = 0
    for p in doc.paragraphs:
        k += 1
        text = " ".join(p.text.split())
        if text:
            out.append(Segment(info.name, f"paragraph {k}", text))
    for t, table in enumerate(doc.tables, 1):
        for r, row in enumerate(table.rows, 1):
            cells = [" ".join(c.text.split()) for c in row.cells]
            text = " ".join(dict.fromkeys(c for c in cells if c))
            if text:
                out.append(Segment(info.name, f"table {t} row {r}", text))
    return out


def read_document(data: bytes, filename: str) -> tuple[list[Segment], FileInfo]:
    """The text segments of one file, and what was read."""
    kind = _kind(filename)
    info = FileInfo(name=filename, kind=kind, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))
    if kind == "pdf":
        if not data.lstrip()[:5] == b"%PDF-":
            raise DocumentError(f"cannot read {filename!r}: not a PDF (it does not start with %PDF-)")
        segs = _read_pdf(data, info)
    elif kind == "docx":
        segs = _read_docx(data, info)
    else:
        if b"\x00" in data[:8192]:
            raise DocumentError(f"refused {filename!r}: binary content in a text file")
        text = _decode(data, filename)
        segs = _paragraphs(_strip_markdown(text) if kind == "markdown" else text, filename)
    info.segments = len(segs)
    return segs, info


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


# ------------------------------------------------------------------ entities

def normalise(name: str) -> str:
    return " ".join(name.split()).casefold()


class TermMatcher:
    def __init__(self, terms: list[str]) -> None:
        clean: dict[str, str] = {}
        for t in terms:
            label = " ".join(str(t).split()).lstrip("#")
            if label and normalise(label) not in clean:
                clean[normalise(label)] = label
        if not clean:
            raise DocumentError("method 'terms' needs a non-empty term list")
        if len(clean) > MAX_TERMS:
            raise DocumentError(f"refused: {len(clean)} terms (limit {MAX_TERMS})")
        self.labels = clean
        alts = sorted(clean, key=lambda k: (-len(k), k))  # longest first, so 'New York City' beats 'New York'
        body = "|".join(r"\s+".join(map(re.escape, k.split())) for k in alts)
        self.pattern = re.compile(rf"(?<!\w)(?:{body})(?!\w)", re.IGNORECASE)

    def __call__(self, sentence: str) -> list[str]:
        return [self.labels[normalise(m.group(0))] for m in self.pattern.finditer(sentence)]


def capitalised(sentence: str) -> list[str]:
    out = []
    for m in _CAP_RUN.finditer(sentence):
        words = m.group(0).split()
        if m.start() == 0 or sentence[:m.start()].strip() in ('"', "'", "(", "["):
            words = words[1:]  # a sentence's first word is capitalised anyway
            while words and words[0].lower() in _CAP_CONNECT:
                words = words[1:]
        while words and words[0] in _CAP_STOP:
            words = words[1:]
        while words and words[-1].lower() in ("of", "the", "and"):
            words = words[:-1]
        name = " ".join(w.rstrip("'’-") for w in words)
        if len(name) >= 2 and not (len(words) == 1 and words[0] in _CAP_STOP):
            out.append(name)
    return out


def spacy_available(model: str = DEFAULT_SPACY_MODEL) -> tuple[bool, str]:
    try:
        import spacy.util
    except ImportError:
        return False, "spaCy is not installed (optional extra 'documents-nlp')"
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", model):
        return False, f"invalid spaCy pipeline name {model!r}"
    if model not in spacy.util.get_installed_models():
        return False, (f"the spaCy pipeline {model!r} is not installed; usde does not download pipelines "
                       "(install one yourself, after checking its licence)")
    return True, ""


class _Spacy:
    def __init__(self, model: str) -> None:
        ok, why = spacy_available(model)
        if not ok:
            raise DocumentError(f"method 'spacy' is unavailable: {why}")
        import spacy

        self.nlp = spacy.load(model, exclude=["lemmatizer", "textcat"])

    def __call__(self, sentence: str) -> list[str]:
        return [" ".join(e.text.split()) for e in self.nlp(sentence).ents if e.label_ in SPACY_LABELS]


class LLMExtractor:
    """Interface for entity and relation extraction by a language model. Off: not built.

    A future implementation would send text to a configured provider and parse its reply
    as plain entity pairs (never executed). No provider is configured and no call is made.
    """

    def available(self) -> tuple[bool, str]:
        return False, ("LLM extraction is off by default and not built: no provider is configured and usde makes "
                       "no calls to language models; use 'terms', 'capitalised' or 'spacy'")


# ------------------------------------------------------------------ extraction

def extract(files: list[tuple[str, bytes]], *, method: EntityMethod = "terms", terms: list[str] | None = None,
            window: int = 1, min_weight: int = 1, spacy_model: str = DEFAULT_SPACY_MODEL,
            cancelled: Any = None) -> Extraction:
    """Read ``files`` (name, bytes) and build their co-occurrence network."""
    t0 = time.perf_counter()
    if method not in METHODS:
        raise DocumentError(f"unknown entity method {method!r}; use one of {', '.join(METHODS)}")
    if method == "llm":
        raise DocumentError(f"method 'llm' is unavailable: {LLMExtractor().available()[1]}")
    if not files:
        raise DocumentError("no documents given")
    if len(files) > MAX_FILES:
        raise DocumentError(f"refused: {len(files)} files (limit {MAX_FILES})")
    total = sum(len(b) for _, b in files)
    if total > MAX_TOTAL_BYTES:
        raise DocumentError(f"refused: the documents hold {total} bytes (limit {MAX_TOTAL_BYTES})")
    if not 1 <= int(window) <= 10:
        raise DocumentError(f"window must be 1 to 10 sentences (got {window})")
    if int(min_weight) < 1:
        raise DocumentError(f"min_weight must be at least 1 (got {min_weight})")
    names = [n for n, _ in files]
    if len(set(names)) != len(names):
        raise DocumentError("two documents have the same file name")
    if method == "terms":
        finder: Any = TermMatcher(list(terms or []))
    elif method == "spacy":
        finder = _Spacy(spacy_model)
    else:
        finder = capitalised

    warnings: list[DiscoveryWarning] = []
    infos: list[FileInfo] = []
    mentions: dict[str, int] = defaultdict(int)
    label_of: dict[str, str] = {}
    files_of: dict[str, set[str]] = defaultdict(set)
    weight: dict[tuple[str, str], int] = defaultdict(int)
    prov: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    n_sentences = 0
    for name, data in files:
        if cancelled is not None and cancelled():
            raise DocumentError("cancelled")
        segs, info = read_document(data, name)
        infos.append(info)
        if info.empty_pages:
            shown = ", ".join(map(str, info.empty_pages[:10])) + (" …" if len(info.empty_pages) > 10 else "")
            warnings.append(DiscoveryWarning(code="scanned-pdf", message=(
                f"{name}: {len(info.empty_pages)} of {info.pages} pages have no text layer (pages {shown}); they "
                "may be scanned images, and usde does no OCR")))
        for seg in segs:
            sents = split_sentences(seg.text)
            info.sentences += len(sents)
            n_sentences += len(sents)
            found: list[list[str]] = []
            for s in sents:
                keys = []
                for label in finder(s):
                    key = normalise(label)
                    if not key:
                        continue
                    label_of.setdefault(key, label)
                    mentions[key] += 1
                    files_of[key].add(name)
                    keys.append(key)
                found.append(sorted(set(keys)))
            for i in range(len(sents)):
                for j in range(i, min(i + int(window), len(sents))):
                    pairs: set[tuple[str, str]] = set()
                    if i == j:
                        pairs = set(combinations(found[i], 2))
                    else:
                        pairs = {(min(a, b), max(a, b)) for a in found[i] for b in found[j] if a != b}
                    for p in sorted(pairs):
                        weight[p] += 1
                        if len(prov[p]) < MAX_PROVENANCE:
                            text = sents[i] if i == j else f"{sents[i]} … {sents[j]}"
                            prov[p].append({"file": name, "where": seg.locator,
                                            "sentences": [i + 1] if i == j else [i + 1, j + 1],
                                            "text": text[:300]})
    if n_sentences == 0:
        raise DocumentError("the documents contain no text (scanned PDFs have no text layer; usde does no OCR)")
    if not mentions:
        raise DocumentError(f"no entities found with method {method!r}")
    keep = {p: w for p, w in weight.items() if w >= int(min_weight)}
    if not keep:
        raise DocumentError(f"no two entities appear within {window} sentence(s) of each other"
                            + (f" at least {min_weight} times" if min_weight > 1 else ""))
    linked = {k for p in keep for k in p}
    isolated = sorted(label_of[k] for k in mentions if k not in linked)
    if method == "capitalised":
        warnings.append(DiscoveryWarning(code="heuristic-entities", message=(
            "entities are runs of capitalised words: names at the start of a sentence, lower-case names and "
            "acronyms in odd positions are missed, and capitalised non-names are kept; check the node list")))
    if n_sentences < FEW_SENTENCES:
        warnings.append(DiscoveryWarning(code="few-sentences", message=(
            f"only {n_sentences} sentences in all documents (fewer than {FEW_SENTENCES}): edge weights rest on very "
            "few co-occurrences")))
    if isolated:
        warnings.append(DiscoveryWarning(code="isolated-entities", severity="info", message=(
            f"{len(isolated)} entit{'y' if len(isolated) == 1 else 'ies'} found but linked to no other (not in the "
            f"network): {', '.join(isolated[:10])}{' …' if len(isolated) > 10 else ''}")))
    nodes = [{"label": label_of[k], "key": k, "mentions": mentions[k], "files": sorted(files_of[k]),
              "linked": k in linked} for k in sorted(mentions, key=lambda k: (-mentions[k], k))]
    edges = [{"source": label_of[a], "target": label_of[b], "weight": w, "evidence_status": "extracted",
              "n_occurrences": w, "provenance": prov[(a, b)], "assumptions": list(ASSUMPTIONS[:2])}
             for (a, b), w in sorted(keep.items(), key=lambda kv: (-kv[1], kv[0]))]
    settings = {"method": method, "window": int(window), "min_weight": int(min_weight),
                "n_terms": len(finder.labels) if isinstance(finder, TermMatcher) else None,
                "spacy_model": spacy_model if method == "spacy" else None, "n_sentences": n_sentences}
    how = {"terms": "a given term list matched on word boundaries, case-insensitively",
           "capitalised": "runs of capitalised words not at the start of a sentence (heuristic)",
           "spacy": f"spaCy named entities ({spacy_model}; labels {', '.join(SPACY_LABELS)})"}[method]
    return Extraction(
        nodes=nodes, edges=edges, isolated=isolated, files=[i.as_dict() for i in infos], warnings=warnings,
        settings=settings, assumptions=list(ASSUMPTIONS), seconds=time.perf_counter() - t0,
        method=(f"co-occurrence network: entities from {how}; two entities are linked when they appear within "
                f"{window} sentence(s) of each other in one segment; weight = number of such sentence pairs"))


def import_extraction(store: Any, root: Any, ext: Extraction, *, name: str,
                      dataset_id: str | None = None) -> tuple[Any, Any]:
    """Store the extracted network as a dataset version and its record beside it."""
    import json
    from pathlib import Path

    from ..schemas import ReaderConfig

    data = ext.edgelist()
    files = ", ".join(f["name"] for f in ext.files)
    ds, ver = store.import_bytes(
        data, f"{re.sub(r'[^A-Za-z0-9_.-]+', '-', name).strip('-') or 'documents'}.edgelist", name=name,
        dataset_id=dataset_id, reader=ReaderConfig(delimiter="\t", has_header=False, format="edgelist"),
        provenance={"evidence_status": "extracted", "source": f"documents: {files}"[:2000],
                    "extraction": f"{ext.settings['method']} entities, window {ext.settings['window']}"})
    folder = Path(root) / "extractions"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{ver.version}.json").write_text(json.dumps(ext.as_dict(), indent=1, ensure_ascii=False))
    return ds, ver


def load_extraction(root: Any, version: str) -> dict[str, Any] | None:
    import json
    from pathlib import Path

    if not re.fullmatch(r"[0-9a-f]{64}", version):
        return None
    p = Path(root) / "extractions" / f"{version}.json"
    return json.loads(p.read_text()) if p.is_file() else None
