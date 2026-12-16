# Data ingestion (USDE)

USDE reads uploaded data with `usde.ingestion.read(data, filename, config)`, stores it with
`usde.datasets.DatasetStore`, and profiles it with `usde.profiling.profile`. This page says what is
read, what is refused and why, and how tables, time series and networks are recognised.

Uploaded data is treated as untrusted: it is read from bytes in memory, nothing in it is ever
executed, and the checks below run before any expensive or risky step.

## Formats

| format | file names | read as | notes |
|---|---|---|---|
| `csv` | `.csv` | table / time series | delimiter `,` unless `ReaderConfig.delimiter` is set |
| `tsv` | `.tsv`, `.tab` | table / time series | tab-separated |
| `json` | `.json` | table / time series | a list of records (`[{"a": 1, "b": 2}, ...]`) or an object of equal-length columns (`{"a": [...], "b": [...]}`); nested values are refused |
| `jsonl` | `.jsonl`, `.ndjson` | table / time series | one JSON object per line |
| `parquet` | `.parquet`, `.pq` | table / time series | only if the optional `pyarrow` is installed (`io` extra); otherwise refused with that reason |
| `excel` | `.xlsx` | table / time series | via openpyxl; `ReaderConfig.sheet` picks a sheet (default: the first). `.xls`, `.xlsm`, `.xlsb` and `.ods` are refused |
| `npy` | `.npy` | array or table | `allow_pickle=False` always |
| `npz` | `.npz` | array or table | `allow_pickle=False` always; `ReaderConfig.array_name` picks the array (default: the first, the others are named in the notes) |
| `edgelist` | `.edgelist`, `.edges`, `.el` | network | `source target [weight]` per line, separated by whitespace or commas; lines starting with `#` are ignored; a first line whose third field is not a number (`source,target,weight`) is taken as a header; a weight on every line or on none |
| `graphml` | `.graphml` | network | via networkx (ElementTree), after the XML checks below |
| `gexf` | `.gexf` | network | via networkx (ElementTree), after the XML checks below |
| `gml` | `.gml` | network | via networkx; nodes keyed by `label` (by `id` if labels are missing or repeated) |

The format comes from the file extension, or from `ReaderConfig.format`. Without a known
extension the first bytes are tried (a NumPy header, a GraphML or GEXF root element, a JSON
bracket); anything else is refused with the list of formats that are read.

`ReaderConfig.has_header = False` reads delimited text and xlsx without a header row; the
columns are then named `c0, c1, ...`.

## Limits

The limits are module constants in `usde.ingestion.readers`:

| limit | constant | value |
|---|---|---|
| upload size | `MAX_BYTES` | 200 MiB |
| rows of a table, or edges of an edge list | `MAX_ROWS` | 5,000,000 |
| columns of a table | `MAX_COLUMNS` | 2,000 |
| nodes of a network | `MAX_NODES` | 2,000,000 |
| total uncompressed size of a zip-based file (xlsx, npz) | `MAX_UNCOMPRESSED` | 1 GiB |
| uncompressed/compressed ratio of any member of a zip-based file | `MAX_COMPRESSION_RATIO` | 200 |

The zip limits are checked from the zip's central directory, before any member is
decompressed. A member whose directory entry under-states its size cannot slip past: the
zip reader stops after the declared number of bytes and then fails the member's CRC check.

## Refusals, and why

Every refusal raises `usde.ingestion.IngestionError` (a `ValueError`) whose message names the
file and the reason. A refused upload is never stored.

* **Pickles** (`.pkl`, `.pickle`, `.joblib`, `.p`, `.pck`, `.pcl`, `.dill`, `.sav`, and any
  content starting with the pickle protocol 2–5 header): loading a pickle runs code chosen by
  whoever made the file. This also covers NumPy object arrays, which need pickle to load:
  `.npy`/`.npz` files are always read with `allow_pickle=False`, and an object array is refused.
* **Archives** (`.zip`, `.tar`, `.gz`, `.tgz`, `.bz2`, `.xz`, `.7z`, `.rar`, `.zst`, ...,
  recognised by name and by their magic bytes): they can hide decompression bombs and many
  files. Upload the data file itself. The two zip-based formats USDE reads, xlsx and npz, are
  accepted only after the zip checks above.
* **XML with entity declarations or an external DTD** (GraphML, GEXF): `<!ENTITY` anywhere, or
  a `<!DOCTYPE ...>` naming `SYSTEM` or `PUBLIC`, is refused before the parser sees the bytes.
  Entity declarations allow exponential expansion ("billion laughs"); external identifiers can
  make a parser read local files or fetch URLs. Only UTF-8 (or ASCII) XML is accepted, so the
  check and the parser read the same characters.
* **Formats without a reader**, including old Excel (`.xls`), macro workbooks (`.xlsm`) and
  anything not in the table above.
* **Anything over a limit.**

## Tables and time series

Columns are typed as `numeric` (floats), `integer`, `boolean`, `datetime`, `categorical` (at
most 50 distinct values, and at most half as many distinct values as values) or `text`. Text
columns whose every value is a date (ISO 8601, or numeric dates such as `31/01/2024 12:00`) are
converted to dates; words such as `March` are not taken for dates.

A table is a **time series** when it has a time column, chosen by the first rule that applies:

1. `ReaderConfig.time_column`, if given (it must exist);
2. none, if `ReaderConfig.no_time_column` is set;
3. a numeric or date column named `t`, `time`, `date`, `datetime`, `timestamp`, `year` or `day`
   (case-insensitive);
4. the first date column;
5. a strictly increasing numeric **first** column whose name looks like a time (`time_s`,
   `elapsed`, `hours`, `t (s)`, ...).

Otherwise the data is a table. The time column gets the role `time` in the schema; a time
column that is not in increasing order is noted.

## Arrays

A 2-D numeric array (from `.npy` or `.npz`) becomes a **table** with columns `x0 .. x{k-1}` (rows
are the first axis), so that it can be profiled and used by the table engines; the array itself
is kept in `LoadedData.array` as well. Arrays of any other dimension stay of kind `array`.
Non-numeric arrays (strings, complex numbers, objects) are refused.

## Networks

Edge lists, GraphML, GEXF and GML become a UNDE `StaticGraph`
(`unde.substrates.StaticGraph.from_edges`). Node labels are mapped to `0 .. n-1` in the order
they are first seen (the file's node order for the XML and GML formats) and kept in
`LoadedData.node_labels`. Self-loops are dropped, and `schema.notes` says how many; duplicate
edges are merged (weights summed) and also counted in the notes. Edge lists are undirected
unless `ReaderConfig.directed` is set; the other formats say themselves whether they are
directed. A numeric `weight` attribute on every edge makes the graph weighted.
`schema.n_nodes`, `schema.n_edges` and `schema.directed` are filled.

## The dataset store

`DatasetStore(root)` keeps, under `root` (default `usde.storage.data_root() / "datasets"`):

```
datasets/<id>.json     the Dataset record: name, description, units, provenance, versions
blobs/<sha256>         the raw bytes of one version
```

* `import_bytes` reads the data first, so data that is refused or unreadable is never stored.
  The version is the SHA-256 of the bytes; importing bytes a dataset already has adds nothing.
  Without `dataset_id` the identifier comes from the name (default: the file name without its
  extension), and an existing dataset of that identifier gets a new version.
* `resolve_version` accepts a full hash or a unique prefix of at least 6 hex characters; `None`
  means the latest version; an ambiguous prefix is an error.
* `read_bytes` (and so `load` and `preview`) re-hashes the blob and raises `TamperedError` if it
  no longer matches its version.
* `set_metadata` changes units, provenance and description only; it adds no version.
* Every identifier and version is checked against `storage.ID_PATTERN` / `storage.VERSION_PATTERN`
  before it is used in a path, so identifiers such as `../x` or `a/b` are refused. Writes are
  atomic (temporary file, then rename).

## Profiling

`usde.profiling.profile(loaded, seed=0)` returns a `DataProfile`: per-column statistics with
robust (MAD) outlier counts; findings (constant, missing, identifier-like, leakage, outliers,
collinearity, gaps, irregular sampling, periodicity, drift); Pearson and Spearman correlations
with Benjamini–Hochberg adjusted p-values; variance inflation factors; for time series the
sampling regularity, gaps, lag-1..10 autocorrelations, Fisher's g periodicity test (only on
regularly sampled series; otherwise listed under `cannot_assess`) and a descriptive drift
measure; for networks density, components, degrees, clustering, assortativity and Louvain
communities (igraph `community_multilevel`, vertex order seeded from `seed`). Recommendations
name the engine that would act on them and are marked available only when that engine's
catalogue status is `implemented`. `DataProfile.to_markdown()` renders a report.

For network datasets `usde dataset profile` also prints the **structure fingerprint**
(`usde.structure`, USDE decision D-21): degree-tail tests, triad and graphlet significance
profiles against degree-preserving nulls, the NetLSD heat trace, spectral, clustering,
k-core, rich-club, path and community patterns. `--no-fingerprint` skips it and `--n-null N`
sets the number of nulls. `usde dataset fingerprint ID [--json]` and
`GET /api/usde/datasets/{id}/fingerprint?version=&seed=&n_null=` return the record alone.
Results are cached per dataset version and settings under `<data root>/fingerprints/`.
Table data get 422 or an error: a fingerprint needs a graph.
