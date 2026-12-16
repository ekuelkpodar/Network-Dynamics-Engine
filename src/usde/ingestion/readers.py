"""Readers: uploaded bytes plus a :class:`~usde.schemas.ReaderConfig` -> :class:`LoadedData`.

Uploaded data is untrusted. Every reader here works on bytes in memory, enforces the
limits below *before* doing expensive work, and never executes anything from the data:

* pickles (and the formats built on them: joblib, ``allow_pickle=True`` NumPy files)
  are refused, because unpickling runs arbitrary code;
* archives are refused, except the two zip-based formats USDE reads (xlsx and npz),
  whose zip directory is checked for total size and compression ratio before a single
  member is decompressed (zip bombs);
* XML (GraphML, GEXF) is refused if it declares an entity or names an external DTD,
  before the parser sees it (billion-laughs and external-entity attacks).

The result is a :class:`LoadedData`: a table (with a detected time column, if any), a
network (a UNDE :class:`~unde.substrates.StaticGraph`) or an array. See
``docs/DATA_INGESTION.md`` for the rules in prose.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ..schemas import DataKind, DataSchema, ReaderConfig, Variable, VariableType

if TYPE_CHECKING:
    from unde.substrates import StaticGraph

# ------------------------------------------------------------------- limits

#: largest upload accepted, in bytes (200 MiB)
MAX_BYTES = 200 * 1024 * 1024
#: most rows in a table (or edges in an edge list)
MAX_ROWS = 5_000_000
#: most columns in a table
MAX_COLUMNS = 2_000
#: most nodes in a network
MAX_NODES = 2_000_000
#: zip-based formats: largest sum of the members' uncompressed sizes (1 GiB)
MAX_UNCOMPRESSED = 1024 * 1024 * 1024
#: zip-based formats: largest uncompressed/compressed ratio of any member
MAX_COMPRESSION_RATIO = 200.0

#: formats with a reader
FORMATS = ("csv", "tsv", "json", "jsonl", "parquet", "excel", "npy", "npz",
           "edgelist", "graphml", "gexf", "gml")

_EXTENSIONS: dict[str, str] = {
    ".csv": "csv", ".tsv": "tsv", ".tab": "tsv", ".json": "json", ".jsonl": "jsonl",
    ".ndjson": "jsonl", ".parquet": "parquet", ".pq": "parquet", ".xlsx": "excel",
    ".npy": "npy", ".npz": "npz", ".edgelist": "edgelist", ".edges": "edgelist",
    ".el": "edgelist", ".graphml": "graphml", ".gexf": "gexf", ".gml": "gml",
}
_FORMAT_ALIASES = {"xlsx": "excel", "edges": "edgelist", "ndjson": "jsonl"}

_PICKLE_EXTENSIONS = (".pkl", ".pickle", ".joblib", ".p", ".pck", ".pcl", ".dill", ".sav")
_ARCHIVE_EXTENSIONS = (".zip", ".tar", ".gz", ".tgz", ".bz2", ".tbz", ".xz", ".txz", ".7z",
                       ".rar", ".zst", ".lz", ".lzma", ".z", ".cab", ".jar")
#: (magic bytes, offset, description)
_ARCHIVE_MAGIC: tuple[tuple[bytes, int, str], ...] = (
    (b"PK\x03\x04", 0, "a zip archive"), (b"PK\x05\x06", 0, "a zip archive"),
    (b"\x1f\x8b", 0, "a gzip file"), (b"BZh", 0, "a bzip2 file"),
    (b"\xfd7zXZ\x00", 0, "an xz file"), (b"7z\xbc\xaf\x27\x1c", 0, "a 7z archive"),
    (b"Rar!\x1a\x07", 0, "a rar archive"), (b"\x28\xb5\x2f\xfd", 0, "a zstd file"),
    (b"ustar", 257, "a tar archive"),
)
_ZIP_FORMATS = ("excel", "npz")

#: exact (case-insensitive) names of a time column
TIME_NAMES = frozenset({"t", "time", "date", "datetime", "timestamp", "year", "day"})
#: names "like a time": accepted for a strictly increasing numeric first column
_TIME_LIKE = re.compile(
    r"^(t|time|times|elapsed|seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|years?|"
    r"months?|epoch|steps?|ticks?|date|timestamp)([ _\-(\[].*)?$|.*time.*",
    re.IGNORECASE,
)
_DATE_LIKE = re.compile(
    r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}([ T]\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?)?$"
)


class IngestionError(ValueError):
    """The data was refused or could not be read; the message says why."""


@dataclass
class LoadedData:
    """Data read into memory: a table (``frame``), a network (``graph``) or an ``array``."""

    kind: DataKind
    schema: DataSchema
    frame: pd.DataFrame | None = None
    graph: StaticGraph | None = None
    array: NDArray[np.float64] | None = None
    #: node labels of a network, in node-index order
    node_labels: list[str] = field(default_factory=list)


# ----------------------------------------------------------- format detection


def _ext(filename: str) -> str:
    name = filename.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return "." + name.rsplit(".", 1)[-1] if "." in name else ""


def _refuse_dangerous(filename: str, data: bytes, fmt: str | None) -> None:
    """Refuse pickles and archives by name and by content, whatever format was requested."""
    ext = _ext(filename)
    if ext in _PICKLE_EXTENSIONS:
        raise IngestionError(
            f"refused {filename!r}: {ext} files are Python pickles, and loading a pickle can run "
            "arbitrary code. Export the data as CSV, Parquet or .npy instead.")
    if len(data) >= 2 and data[0] == 0x80 and 2 <= data[1] <= 5:
        raise IngestionError(
            f"refused {filename!r}: the content is a Python pickle, and loading a pickle can run "
            "arbitrary code. Export the data as CSV, Parquet or .npy instead.")
    if ext in _ARCHIVE_EXTENSIONS:
        raise IngestionError(
            f"refused {filename!r}: archives ({ext}) are not accepted, because they can hide "
            "decompression bombs and many files. Upload the data file itself.")
    for magic, offset, what in _ARCHIVE_MAGIC:
        if data[offset:offset + len(magic)] == magic:
            if magic.startswith(b"PK") and fmt in _ZIP_FORMATS:
                return  # xlsx and npz are zips; their directory is checked separately
            raise IngestionError(
                f"refused {filename!r}: the content is {what}; archives are not accepted, because "
                "they can hide decompression bombs and many files. Upload the data file itself.")


def detect_format(filename: str, data: bytes) -> str:
    """The format of an upload, from its file name (and, failing that, its first bytes).

    Raises :class:`IngestionError` for refused content (pickles, archives) and for
    formats without a reader.
    """
    ext = _ext(filename)
    fmt = _EXTENSIONS.get(ext)
    if fmt is None and ext in (".xls", ".xlsm", ".xlsb", ".ods"):
        _refuse_dangerous(filename, data, None)
        raise IngestionError(
            f"refused {filename!r}: {ext} spreadsheets are not supported (only .xlsx). "
            "Save the sheet as .xlsx or CSV.")
    _refuse_dangerous(filename, data, fmt)
    if fmt is not None:
        return fmt
    head = data[:512].lstrip()
    if data[:6] == b"\x93NUMPY":
        return "npy"
    if head.startswith(b"<"):
        if b"<graphml" in data[:4096]:
            return "graphml"
        if b"<gexf" in data[:4096]:
            return "gexf"
    if head[:1] in (b"{", b"["):
        return "json"
    shown = ext or "no extension"
    raise IngestionError(
        f"cannot read {filename!r} ({shown}): the format is not one USDE reads "
        f"({', '.join(FORMATS)}). Rename the file or set the reader format explicitly.")


# ------------------------------------------------------------------ checks


def check_zip(data: bytes, filename: str) -> None:
    """Check a zip's directory (sizes and ratios) without decompressing anything."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            infos = zf.infolist()
    except zipfile.BadZipFile as e:
        raise IngestionError(f"cannot read {filename!r}: not a valid zip container ({e})") from e
    total = 0
    for info in infos:
        total += info.file_size
        if info.file_size > 0:
            ratio = info.file_size / max(info.compress_size, 1)
            if ratio > MAX_COMPRESSION_RATIO or info.compress_size == 0:
                raise IngestionError(
                    f"refused {filename!r}: member {info.filename!r} expands {ratio:.0f}-fold "
                    f"(limit {MAX_COMPRESSION_RATIO:.0f}); this looks like a decompression bomb.")
    if total > MAX_UNCOMPRESSED:
        raise IngestionError(
            f"refused {filename!r}: its members expand to {total} bytes "
            f"(limit {MAX_UNCOMPRESSED}); this looks like a decompression bomb.")


_ENTITY = re.compile(r"<!ENTITY", re.IGNORECASE)
_EXTERNAL_DOCTYPE = re.compile(r"<!DOCTYPE[^>\[]*?\b(SYSTEM|PUBLIC)\b", re.IGNORECASE)


def check_xml(data: bytes, filename: str) -> bytes:
    """Refuse XML that declares entities or an external DTD; return the bytes to parse.

    Only UTF-8 (or ASCII) XML is accepted, so that the check reads the same characters
    the parser will.
    """
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise IngestionError(f"refused {filename!r}: only UTF-8 XML is accepted ({e})") from e
    decl = re.match(r"\s*<\?xml[^>]*encoding\s*=\s*[\"']([^\"']+)", text)
    if decl and decl.group(1).lower().replace("_", "-") not in ("utf-8", "utf8", "ascii", "us-ascii"):
        raise IngestionError(
            f"refused {filename!r}: only UTF-8 XML is accepted (declared {decl.group(1)!r})")
    if _ENTITY.search(text):
        raise IngestionError(
            f"refused {filename!r}: the XML declares an entity (<!ENTITY>); entity declarations "
            "can expand without bound or read local files, so they are not accepted.")
    if _EXTERNAL_DOCTYPE.search(text):
        raise IngestionError(
            f"refused {filename!r}: the XML names an external DTD (DOCTYPE with SYSTEM or PUBLIC); "
            "external references are not fetched or accepted.")
    return data


def _check_shape(n_rows: int, n_cols: int, filename: str) -> None:
    if n_rows > MAX_ROWS:
        raise IngestionError(f"refused {filename!r}: {n_rows} rows (limit {MAX_ROWS})")
    if n_cols > MAX_COLUMNS:
        raise IngestionError(f"refused {filename!r}: {n_cols} columns (limit {MAX_COLUMNS})")


# ----------------------------------------------------------------- tables


def _decode(data: bytes, filename: str) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            return data.decode("latin-1")
        except UnicodeDecodeError as e:  # pragma: no cover - latin-1 decodes any byte
            raise IngestionError(f"cannot decode {filename!r} as text: {e}") from e


def _read_delimited(data: bytes, filename: str, config: ReaderConfig, sep: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.BytesIO(data), sep=config.delimiter or sep,
                         header=0 if config.has_header else None, nrows=MAX_ROWS + 1,
                         engine="c", encoding_errors="replace")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError) as e:
        raise IngestionError(f"cannot read {filename!r} as delimited text: {e}") from e
    return df


def _frame_from_json_value(value: Any, filename: str) -> pd.DataFrame:
    if isinstance(value, list):
        if not all(isinstance(r, dict) for r in value):
            raise IngestionError(
                f"cannot read {filename!r}: a JSON list must contain objects (one per row)")
        _check_shape(len(value), 0, filename)
        df = pd.DataFrame.from_records(value)
    elif isinstance(value, dict):
        if not all(isinstance(v, list) for v in value.values()):
            raise IngestionError(
                f"cannot read {filename!r}: a JSON object must map column names to lists")
        lengths = {len(v) for v in value.values()}
        if len(lengths) > 1:
            raise IngestionError(f"cannot read {filename!r}: the columns have different lengths")
        df = pd.DataFrame(value)
    else:
        raise IngestionError(
            f"cannot read {filename!r}: expected a list of records or an object of columns")
    for col in df.columns:
        s = df[col]
        if s.dtype == object and s.map(lambda v: isinstance(v, (dict, list))).any():
            raise IngestionError(
                f"cannot read {filename!r}: column {col!r} holds nested values; flatten them first")
    return df


def _read_json(data: bytes, filename: str) -> pd.DataFrame:
    try:
        value = json.loads(_decode(data, filename))
    except json.JSONDecodeError as e:
        raise IngestionError(f"cannot read {filename!r} as JSON: {e}") from e
    return _frame_from_json_value(value, filename)


def _read_jsonl(data: bytes, filename: str) -> pd.DataFrame:
    rows: list[Any] = []
    for i, line in enumerate(_decode(data, filename).splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise IngestionError(f"cannot read {filename!r}: line {i} is not JSON ({e})") from e
        if len(rows) > MAX_ROWS:
            _check_shape(len(rows), 0, filename)
    return _frame_from_json_value(rows, filename)


def _read_parquet(data: bytes, filename: str) -> pd.DataFrame:
    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise IngestionError(
            f"cannot read {filename!r}: Parquet needs the optional dependency pyarrow "
            "(install the 'io' extra), which is not installed.") from e
    try:
        pf = pq.ParquetFile(io.BytesIO(data))
        _check_shape(int(pf.metadata.num_rows), int(pf.metadata.num_columns), filename)
        df: pd.DataFrame = pf.read().to_pandas()
    except IngestionError:
        raise
    except Exception as e:  # pyarrow raises its own error types
        raise IngestionError(f"cannot read {filename!r} as Parquet: {e}") from e
    return df


def _read_excel(data: bytes, filename: str, config: ReaderConfig) -> pd.DataFrame:
    check_zip(data, filename)
    try:
        df = pd.read_excel(io.BytesIO(data), sheet_name=config.sheet or 0, engine="openpyxl",
                           header=0 if config.has_header else None, nrows=MAX_ROWS + 1)
    except Exception as e:  # openpyxl raises several error types for broken workbooks
        raise IngestionError(f"cannot read {filename!r} as an xlsx workbook: {e}") from e
    if not isinstance(df, pd.DataFrame):  # pragma: no cover - one sheet was asked for
        raise IngestionError(f"cannot read {filename!r}: expected one sheet")
    return df


# ----------------------------------------------------------------- arrays


def _numeric_array(arr: NDArray[Any], filename: str) -> NDArray[np.float64]:
    if arr.dtype.kind not in "biuf":
        raise IngestionError(
            f"refused {filename!r}: array dtype {arr.dtype} is not numeric (bool, integer or float)")
    return np.asarray(arr, dtype=np.float64)


def _read_npy(data: bytes, filename: str) -> NDArray[Any]:
    try:
        return np.asarray(np.load(io.BytesIO(data), allow_pickle=False))
    except ValueError as e:
        raise IngestionError(
            f"refused {filename!r}: cannot load the array without pickles ({e}); object arrays "
            "need pickle, which can run arbitrary code.") from e
    except Exception as e:
        raise IngestionError(f"cannot read {filename!r} as .npy: {e}") from e


def _read_npz(data: bytes, filename: str, config: ReaderConfig, notes: list[str]) -> NDArray[Any]:
    check_zip(data, filename)
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as npz:
            names = list(npz.files)
            if not names:
                raise IngestionError(f"cannot read {filename!r}: the .npz archive holds no arrays")
            name = config.array_name or names[0]
            if name not in names:
                raise IngestionError(
                    f"cannot read {filename!r}: no array {name!r} (has {', '.join(names)})")
            if len(names) > 1:
                notes.append(f"read array {name!r} of {len(names)} ({', '.join(names)})")
            arr = np.asarray(npz[name])
    except IngestionError:
        raise
    except ValueError as e:
        raise IngestionError(
            f"refused {filename!r}: cannot load the array without pickles ({e}); object arrays "
            "need pickle, which can run arbitrary code.") from e
    except Exception as e:
        raise IngestionError(f"cannot read {filename!r} as .npz: {e}") from e
    return arr


def _from_array(arr: NDArray[Any], filename: str, fmt: str, config: ReaderConfig,
                notes: list[str]) -> LoadedData:
    """2-D numeric arrays become tables (columns x0..x{k-1}); everything else stays an array."""
    values = _numeric_array(arr, filename)
    notes.append(f"array of shape {tuple(arr.shape)} and dtype {arr.dtype}")
    if values.ndim == 2:
        _check_shape(values.shape[0], values.shape[1], filename)
        frame = pd.DataFrame(values, columns=[f"x{i}" for i in range(values.shape[1])])
        notes.append("2-D numeric array read as a table: rows are the first axis, columns x0..x"
                     f"{values.shape[1] - 1}")
        loaded = _from_frame(frame, filename, config, notes)
        loaded.array = values
        return loaded
    n0 = int(values.shape[0]) if values.ndim else 1
    schema = DataSchema(kind="array", n_rows=n0, notes=notes)
    return LoadedData(kind="array", schema=schema, array=values)


# ------------------------------------------------------------ time detection


def _parse_datetime_text(s: pd.Series) -> pd.Series | None:
    """The column as datetimes if every non-missing value parses as a date, else ``None``.

    Only ISO 8601 and plain numeric dates (``2024-01-31``, ``31/01/2024 12:00``) are
    tried, so that words such as ``March`` are not taken for dates.
    """
    values = s.dropna()
    if values.empty or not all(isinstance(v, str) for v in values):
        return None
    strs = values.astype(str).str.strip()
    if not strs.str.contains(r"\d", regex=True).all():
        return None
    try:
        parsed = pd.to_datetime(s, format="ISO8601", errors="coerce")
    except (ValueError, TypeError):
        parsed = None
    if parsed is not None and parsed[s.notna()].notna().all():
        return parsed
    if not strs.str.match(_DATE_LIKE).all():
        return None
    try:
        parsed = pd.to_datetime(s, format="mixed", errors="coerce")
    except (ValueError, TypeError):
        return None
    return parsed if parsed[s.notna()].notna().all() else None


def _strictly_increasing(s: pd.Series) -> bool:
    v = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
    return bool(v.size >= 2 and np.all(np.isfinite(v)) and np.all(np.diff(v) > 0))


def _usable_time(s: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)) or \
        bool(pd.api.types.is_datetime64_any_dtype(s))


def detect_time_column(frame: pd.DataFrame, config: ReaderConfig) -> tuple[str | None, str]:
    """The time column (or ``None``) and the rule that chose it.

    Rules, in order: an explicit ``config.time_column``; none if ``config.no_time_column``;
    a numeric or date column named t/time/date/datetime/timestamp/year/day; the first
    date column; a strictly increasing numeric first column whose name looks like a time.
    """
    if config.time_column is not None:
        if config.time_column not in frame.columns:
            raise IngestionError(f"time column {config.time_column!r} is not a column of the data")
        return config.time_column, "given in the reader configuration"
    if config.no_time_column:
        return None, ""
    for col in frame.columns:
        if str(col).strip().lower() in TIME_NAMES and _usable_time(frame[col]):
            return str(col), f"named {col!r}"
    for col in frame.columns:
        if pd.api.types.is_datetime64_any_dtype(frame[col]):
            return str(col), f"{col!r} holds dates"
    if len(frame.columns):
        first = frame.columns[0]
        if _TIME_LIKE.match(str(first)) and pd.api.types.is_numeric_dtype(frame[first]) \
                and not pd.api.types.is_bool_dtype(frame[first]) and _strictly_increasing(frame[first]):
            return str(first), f"first column {first!r} is strictly increasing and named like a time"
    return None, ""


# ----------------------------------------------------------------- schema


def infer_dtype(s: pd.Series) -> VariableType:
    """The variable type of a column (numeric, integer, boolean, categorical, datetime, text)."""
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if isinstance(s.dtype, pd.CategoricalDtype):
        return "categorical"
    if pd.api.types.is_integer_dtype(s):
        return "integer"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    values = s.dropna()
    if len(values) and all(isinstance(v, (bool, np.bool_)) for v in values):
        return "boolean"
    n_unique = int(values.nunique())
    if len(values) == 0 or (n_unique <= 50 and n_unique <= 0.5 * len(values)):
        return "categorical"
    return "text"


def _from_frame(df: pd.DataFrame, filename: str, config: ReaderConfig,
                notes: list[str]) -> LoadedData:
    _check_shape(len(df), len(df.columns), filename)
    if not config.has_header and all(isinstance(c, (int, np.integer)) for c in df.columns):
        df.columns = pd.Index([f"c{i}" for i in range(len(df.columns))])
    else:
        df.columns = pd.Index([str(c) for c in df.columns])
    if df.columns.duplicated().any():
        dupes = sorted(set(df.columns[df.columns.duplicated()]))
        raise IngestionError(f"cannot read {filename!r}: duplicate column names {dupes}")
    for col in list(df.columns):
        s = df[col]
        if not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
                or pd.api.types.is_datetime64_any_dtype(s)):
            parsed = _parse_datetime_text(s)
            if parsed is not None:
                df[col] = parsed
                notes.append(f"column {col!r} read as dates")
    time_col, why = detect_time_column(df, config)
    if time_col is not None and not pd.api.types.is_datetime64_any_dtype(df[time_col]) \
            and not pd.api.types.is_numeric_dtype(df[time_col]):
        parsed = _parse_datetime_text(df[time_col])
        if parsed is None:
            raise IngestionError(f"time column {time_col!r} is neither numeric nor dates")
        df[time_col] = parsed
    if time_col is not None:
        notes.append(f"time column {time_col!r}: {why}")
        t = df[time_col]
        tv = t.astype("int64") if pd.api.types.is_datetime64_any_dtype(t) else t
        if not pd.Series(tv).dropna().is_monotonic_increasing:
            notes.append(f"time column {time_col!r} is not sorted in increasing order")
    variables = [
        Variable(name=c, dtype=infer_dtype(df[c]), role="time" if c == time_col else None)
        for c in df.columns
    ]
    kind: DataKind = "time-series" if time_col is not None else "table"
    schema = DataSchema(kind=kind, variables=variables, time_column=time_col, n_rows=len(df),
                        notes=notes)
    return LoadedData(kind=kind, schema=schema, frame=df)


# ---------------------------------------------------------------- networks


def _graph_data(labels: list[str], src: list[int], dst: list[int], weights: list[float] | None,
                directed: bool, filename: str, notes: list[str]) -> LoadedData:
    from unde.substrates import StaticGraph

    n = len(labels)
    if n > MAX_NODES:
        raise IngestionError(f"refused {filename!r}: {n} nodes (limit {MAX_NODES})")
    s = np.asarray(src, dtype=np.int64)
    d = np.asarray(dst, dtype=np.int64)
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    if w is not None and not np.all(np.isfinite(w)):
        raise IngestionError(f"cannot read {filename!r}: edge weights must be finite numbers")
    loops = s == d
    n_loops = int(loops.sum())
    if n_loops:
        notes.append(f"{n_loops} self-loop{'s' if n_loops != 1 else ''} dropped")
        s, d = s[~loops], d[~loops]
        w = None if w is None else w[~loops]
    graph = StaticGraph.from_edges(n, s, d, w, directed=directed)
    merged = int(s.size) - graph.n_edges
    if merged > 0:
        how = "weights summed" if w is not None else "kept once"
        notes.append(f"{merged} duplicate edge{'s' if merged != 1 else ''} merged ({how})")
    schema = DataSchema(kind="network", n_rows=graph.n_edges, n_nodes=n, n_edges=graph.n_edges,
                        directed=directed, notes=notes)
    return LoadedData(kind="network", schema=schema, graph=graph, node_labels=labels)


def _read_edgelist(data: bytes, filename: str, config: ReaderConfig,
                   notes: list[str]) -> LoadedData:
    index: dict[str, int] = {}
    labels: list[str] = []
    src: list[int] = []
    dst: list[int] = []
    weights: list[float] = []
    n_weighted = 0

    def node(label: str) -> int:
        i = index.get(label)
        if i is None:
            i = index[label] = len(labels)
            labels.append(label)
            if len(labels) > MAX_NODES:
                raise IngestionError(f"refused {filename!r}: more than {MAX_NODES} nodes")
        return i

    for lineno, raw in enumerate(_decode(data, filename).splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if config.delimiter:
            parts = [p.strip() for p in line.split(config.delimiter)]
        elif "," in line:
            parts = [p.strip() for p in line.split(",")]
        else:
            parts = line.split()
        if len(parts) not in (2, 3) or not parts[0] or not parts[1]:
            raise IngestionError(
                f"cannot read {filename!r}: line {lineno} should be 'source target [weight]', "
                f"got {raw!r}")
        w = 1.0
        if len(parts) == 3:
            try:
                w = float(parts[2])
            except ValueError as e:
                if not src and config.has_header:
                    continue  # a header line such as "source,target,weight"
                raise IngestionError(
                    f"cannot read {filename!r}: line {lineno} has a non-numeric weight {parts[2]!r}"
                ) from e
            n_weighted += 1
        src.append(node(parts[0]))
        dst.append(node(parts[1]))
        weights.append(w)
        if len(src) > MAX_ROWS:
            raise IngestionError(f"refused {filename!r}: more than {MAX_ROWS} edges")
    if not src:
        raise IngestionError(f"cannot read {filename!r}: no edges found")
    if 0 < n_weighted < len(src):
        raise IngestionError(
            f"cannot read {filename!r}: {n_weighted} of {len(src)} edges have a weight; "
            "give a weight on every line or on none")
    return _graph_data(labels, src, dst, weights if n_weighted else None, config.directed,
                       filename, notes)


def _from_networkx(g: Any, filename: str, notes: list[str]) -> LoadedData:
    labels = [str(v) for v in g.nodes]
    if len(labels) > MAX_NODES:
        raise IngestionError(f"refused {filename!r}: {len(labels)} nodes (limit {MAX_NODES})")
    if len(set(labels)) != len(labels):
        raise IngestionError(f"cannot read {filename!r}: node labels are not unique as text")
    index = {v: i for i, v in enumerate(g.nodes)}
    src: list[int] = []
    dst: list[int] = []
    raw_w: list[Any] = []
    for u, v, attrs in g.edges(data=True):
        src.append(index[u])
        dst.append(index[v])
        raw_w.append(attrs.get("weight"))
    if len(src) > MAX_ROWS:
        raise IngestionError(f"refused {filename!r}: {len(src)} edges (limit {MAX_ROWS})")
    weights: list[float] | None = None
    if raw_w and all(isinstance(w, (int, float)) and not isinstance(w, bool) for w in raw_w):
        weights = [float(w) for w in raw_w]
    elif any(w is not None for w in raw_w):
        notes.append("edge 'weight' attribute missing or non-numeric on some edges; read unweighted")
    return _graph_data(labels, src, dst, weights, bool(g.is_directed()), filename, notes)


def _read_xml_graph(data: bytes, filename: str, fmt: str, notes: list[str]) -> LoadedData:
    import networkx as nx

    safe = check_xml(data, filename)
    try:
        g = nx.read_graphml(io.BytesIO(safe)) if fmt == "graphml" else \
            nx.read_gexf(io.BytesIO(safe))
    except Exception as e:  # ElementTree and networkx raise several error types
        raise IngestionError(f"cannot read {filename!r} as {fmt}: {e}") from e
    return _from_networkx(g, filename, notes)


def _read_gml(data: bytes, filename: str, notes: list[str]) -> LoadedData:
    import networkx as nx

    text = _decode(data, filename)
    try:
        g = nx.parse_gml(text, label="label")
    except Exception:
        try:
            g = nx.parse_gml(text, label="id")
        except Exception as e:  # networkx raises NetworkXError and ValueError
            raise IngestionError(f"cannot read {filename!r} as GML: {e}") from e
    return _from_networkx(g, filename, notes)


# ------------------------------------------------------------------- entry


def read(data: bytes, filename: str, config: ReaderConfig) -> LoadedData:
    """Read uploaded ``data`` (named ``filename``) according to ``config``.

    Raises :class:`IngestionError` if the data is refused or cannot be read.
    """
    if len(data) > MAX_BYTES:
        raise IngestionError(f"refused {filename!r}: {len(data)} bytes (limit {MAX_BYTES})")
    if not data:
        raise IngestionError(f"cannot read {filename!r}: the file is empty")
    if config.format is not None:
        fmt = _FORMAT_ALIASES.get(config.format.lower(), config.format.lower())
        if fmt not in FORMATS:
            raise IngestionError(f"unknown format {config.format!r} (known: {', '.join(FORMATS)})")
        _refuse_dangerous(filename, data, fmt)
    else:
        fmt = detect_format(filename, data)
    notes: list[str] = []
    if fmt == "csv":
        return _from_frame(_read_delimited(data, filename, config, ","), filename, config, notes)
    if fmt == "tsv":
        return _from_frame(_read_delimited(data, filename, config, "\t"), filename, config, notes)
    if fmt == "json":
        return _from_frame(_read_json(data, filename), filename, config, notes)
    if fmt == "jsonl":
        return _from_frame(_read_jsonl(data, filename), filename, config, notes)
    if fmt == "parquet":
        return _from_frame(_read_parquet(data, filename), filename, config, notes)
    if fmt == "excel":
        return _from_frame(_read_excel(data, filename, config), filename, config, notes)
    if fmt == "npy":
        return _from_array(_read_npy(data, filename), filename, fmt, config, notes)
    if fmt == "npz":
        return _from_array(_read_npz(data, filename, config, notes), filename, fmt, config, notes)
    if fmt == "edgelist":
        return _read_edgelist(data, filename, config, notes)
    if fmt in ("graphml", "gexf"):
        return _read_xml_graph(data, filename, fmt, notes)
    return _read_gml(data, filename, notes)
