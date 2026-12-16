# Security and privacy (USDE)

USDE accepts data and settings from users and turns them into stored datasets, equations and
reports. This page records how each part of USDE protects the machine it runs on and the data it
holds. Each part has its own section.

## Data ingestion

Uploaded files are untrusted. The rules are in `usde.ingestion.readers` and described in full in
[DATA_INGESTION.md](DATA_INGESTION.md).

* **No code execution from data.** Pickle-based files (`.pkl`, `.pickle`, `.joblib`, ... and any
  content with a pickle header) are refused by name and by content. NumPy files are always loaded
  with `allow_pickle=False`; object arrays are refused. JSON is parsed with the standard library
  parser; GML is parsed without a destringizer, so no value is evaluated.
* **Bounded resources.** Uploads are limited to 200 MiB, 5,000,000 rows (or edges), 2,000
  columns and 2,000,000 nodes. The zip-based formats (xlsx, npz) are checked from the zip
  directory before decompression: at most 1 GiB uncompressed in total and a compression ratio of
  at most 200 for every member (zip bombs).
* **No archives.** Zip, tar, gzip, 7z, rar and similar archives are refused by name and by magic
  bytes; only xlsx and npz, which are zips, are opened, after the checks above.
* **Safe XML.** GraphML and GEXF are refused if they declare an entity (`<!ENTITY`) or name an
  external DTD (`<!DOCTYPE ... SYSTEM|PUBLIC`), before they are parsed; this blocks entity
  expansion attacks and reads of local files or URLs. Only UTF-8 XML is accepted, so the check
  sees the characters the parser sees.
* **Read before store.** Data is read (and so checked) before anything is written; refused data
  is never stored.
* **Integrity.** Each stored version is the SHA-256 of its bytes. Every read re-hashes the blob
  and raises `TamperedError` if it changed.
* **No path traversal.** Dataset identifiers and versions are validated against fixed patterns
  (`storage.ID_PATTERN`, `storage.VERSION_PATTERN`) before they are used in a path; `../x`,
  `a/b` and similar are refused. Writes are atomic.
* **Privacy.** Datasets stay in the local data directory (`$USDE_DATA_DIR`, or the UNDE data
  directory); ingestion and profiling make no network requests. Provenance and units are free
  text supplied by the user and stored with the dataset record.
