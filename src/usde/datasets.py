"""The dataset store: uploaded bytes, versioned by content hash, with their metadata.

Layout under the store root (default ``usde.storage.data_root() / "datasets"``)::

    datasets/<id>.json     a Dataset record: name, metadata and its versions
    blobs/<sha256>         the raw uploaded bytes of one version

A version is the SHA-256 of the uploaded bytes, so the same bytes are stored once
and a version can be checked against its blob at every read (:class:`TamperedError`
on mismatch). Data is read (and so validated and refused if need be) *before* anything
is written. Every identifier and version is checked against
:data:`usde.storage.ID_PATTERN` / :data:`usde.storage.VERSION_PATTERN` before it is
used in a path, so no request can reach outside the store.
"""

from __future__ import annotations

import math
import re
import threading
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import storage
from .ingestion.readers import LoadedData, detect_format, read
from .schemas import Dataset, DatasetRef, DatasetVersion, ReaderConfig, utcnow


class TamperedError(RuntimeError):
    """A stored blob no longer matches the SHA-256 it was stored under."""


class UnknownDataset(KeyError):
    """No dataset (or no version of it) with that identifier."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else "unknown dataset"


def slugify(name: str) -> str:
    """A valid dataset identifier derived from a human name (``"My data.csv"`` -> ``"my-data-csv"``)."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if not slug or not slug[0].isalpha():
        slug = "d-" + slug if slug else "dataset"
    slug = slug[:64].rstrip("-")
    if len(slug) < 3:
        slug = (slug + "-data")[:64]
    return storage.check_id(slug, "dataset id")


def _check_version(version: str) -> str:
    if not isinstance(version, str) or not storage.VERSION_PATTERN.fullmatch(version):
        raise ValueError(f"invalid version: {version!r} (6 to 64 lower-case hex characters)")
    return version


def json_safe(value: Any) -> Any:
    """A JSON-serialisable form of a cell value (NaN and missing become ``None``)."""
    if value is None:
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return None if pd.isna(value) else value.isoformat()
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


class DatasetStore:
    """Versioned storage of uploaded datasets (see the module docstring for the layout)."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else storage.data_root() / "datasets"
        self._records = self.root / "datasets"
        self._blobs = self.root / "blobs"
        self._lock = threading.RLock()

    # -- paths --------------------------------------------------------------
    def _record_path(self, dataset_id: str) -> Path:
        return self._records / f"{storage.check_id(dataset_id, 'dataset id')}.json"

    def _blob_path(self, version: str) -> Path:
        v = _check_version(version)
        if len(v) != 64:
            raise ValueError(f"a blob needs a full SHA-256 version, got {version!r}")
        return self._blobs / v

    def _save(self, ds: Dataset) -> None:
        storage.atomic_write_json(self._record_path(ds.id), ds)

    # -- import ---------------------------------------------------------------
    def import_bytes(
        self,
        data: bytes,
        filename: str,
        *,
        name: str | None = None,
        dataset_id: str | None = None,
        reader: ReaderConfig | None = None,
        description: str = "",
        units: dict[str, str] | None = None,
        provenance: dict[str, str] | None = None,
    ) -> tuple[Dataset, DatasetVersion]:
        """Read ``data`` and store it as a version of a dataset.

        The data is read first, so bad data is never stored. The version is the SHA-256
        of the bytes; importing bytes the dataset already has adds nothing and returns
        the existing version. Without ``dataset_id`` the identifier is derived from
        ``name`` (default: the file name without extension); if that dataset exists the
        upload becomes a new version of it. ``units`` and ``provenance`` are merged into
        the dataset's metadata; a non-empty ``description`` replaces it.
        """
        config = (reader or ReaderConfig()).model_copy()
        loaded = read(data, filename, config)
        if config.format is None:
            config.format = detect_format(filename, data)
        display = name or Path(filename.replace("\\", "/")).stem or "dataset"
        ds_id = storage.check_id(dataset_id, "dataset id") if dataset_id else slugify(display)
        version = storage.sha256_bytes(data)
        with self._lock:
            path = self._record_path(ds_id)
            if path.exists():
                ds = self.get(ds_id)
            else:
                ds = Dataset(id=ds_id, name=display, description=description, created=utcnow())
            for v in ds.versions:
                if v.version == version:
                    return ds, v
            blob = self._blob_path(version)
            if not blob.exists() or storage.sha256_file(blob) != version:
                storage.atomic_write_bytes(blob, data)
            dv = DatasetVersion(version=version, created=utcnow(), filename=Path(filename).name,
                                format=config.format, size_bytes=len(data), reader=config,
                                data_schema=loaded.schema)
            ds.versions.append(dv)
            if description:
                ds.description = description
            ds.units.update(units or {})
            ds.provenance.update(provenance or {})
            self._save(ds)
            return ds, dv

    # -- queries ------------------------------------------------------------
    def list(self) -> list[Dataset]:
        """All datasets, sorted by identifier (records that fail to validate are skipped)."""
        out: list[Dataset] = []
        if not self._records.exists():
            return out
        for p in sorted(self._records.glob("*.json")):
            if not storage.ID_PATTERN.fullmatch(p.stem):
                continue
            try:
                out.append(Dataset.model_validate(storage.read_json(p)))
            except (ValueError, OSError):
                continue
        return out

    def get(self, dataset_id: str) -> Dataset:
        """The dataset record; :class:`UnknownDataset` if there is none."""
        path = self._record_path(dataset_id)
        if not path.exists():
            raise UnknownDataset(f"no dataset {dataset_id!r}")
        ds = Dataset.model_validate(storage.read_json(path))
        if ds.id != dataset_id:
            raise TamperedError(f"dataset record {path.name} names a different id ({ds.id!r})")
        return ds

    def resolve_version(self, dataset_id: str, version_or_prefix: str | None) -> DatasetVersion:
        """A version by full hash or unique prefix (>= 6 hex characters); ``None`` is the latest."""
        ds = self.get(dataset_id)
        if not ds.versions:
            raise UnknownDataset(f"dataset {dataset_id!r} has no versions")
        if version_or_prefix is None:
            return ds.versions[-1]
        prefix = _check_version(version_or_prefix)
        matches = [v for v in ds.versions if v.version.startswith(prefix)]
        if not matches:
            raise UnknownDataset(f"dataset {dataset_id!r} has no version {prefix!r}")
        if len(matches) > 1:
            raise ValueError(f"version prefix {prefix!r} of dataset {dataset_id!r} is ambiguous "
                             f"({len(matches)} versions match)")
        return matches[0]

    def read_bytes(self, dataset_id: str, version: str) -> bytes:
        """The stored bytes of a version, re-hashed; :class:`TamperedError` if they changed."""
        dv = self.resolve_version(dataset_id, version)
        path = self._blob_path(dv.version)
        if not path.exists():
            raise TamperedError(f"the blob of {dataset_id}@{dv.version[:12]} is missing")
        data = path.read_bytes()
        if storage.sha256_bytes(data) != dv.version:
            raise TamperedError(
                f"the blob of {dataset_id}@{dv.version[:12]} does not match its SHA-256; "
                "it was modified after import")
        return data

    def load(self, dataset_id: str, version: str | None = None) -> LoadedData:
        """Read a stored version into memory with the reader configuration it was imported with."""
        dv = self.resolve_version(dataset_id, version)
        return read(self.read_bytes(dataset_id, dv.version), dv.filename, dv.reader)

    def preview(self, dataset_id: str, version: str | None = None, n: int = 20) -> dict[str, Any]:
        """A JSON-safe preview: columns and first rows, or node/edge counts and first edges."""
        dv = self.resolve_version(dataset_id, version)
        loaded = self.load(dataset_id, dv.version)
        n = max(0, int(n))
        out: dict[str, Any] = {"dataset_id": dataset_id, "version": dv.version,
                               "kind": loaded.kind, "notes": list(loaded.schema.notes)}
        if loaded.frame is not None:
            df = loaded.frame
            out["columns"] = [str(c) for c in df.columns]
            out["dtypes"] = {v.name: v.dtype for v in loaded.schema.variables}
            out["time_column"] = loaded.schema.time_column
            out["n_rows"] = len(df)
            out["rows"] = [[json_safe(x) for x in row]
                           for row in df.head(n).itertuples(index=False, name=None)]
        elif loaded.graph is not None:
            g = loaded.graph
            labels = loaded.node_labels
            out["n_nodes"] = g.n_nodes
            out["n_edges"] = g.n_edges
            out["directed"] = g.directed
            edges: list[list[Any]] = []
            for u in range(g.n_nodes):
                for k in range(int(g.indptr[u]), int(g.indptr[u + 1])):
                    v = int(g.indices[k])
                    if not g.directed and v < u:
                        continue
                    w = 1.0 if g.weights is None else float(g.weights[k])
                    edges.append([labels[u], labels[v], json_safe(w)])
                    if len(edges) >= n:
                        break
                if len(edges) >= n:
                    break
            out["edges"] = edges
        elif loaded.array is not None:
            arr = loaded.array
            out["shape"] = list(arr.shape)
            flat = arr.reshape(-1)[:n] if arr.ndim != 1 else arr[:n]
            out["values"] = [json_safe(x) for x in flat]
        return out

    # -- metadata -----------------------------------------------------------
    def set_metadata(
        self,
        dataset_id: str,
        *,
        units: dict[str, str] | None = None,
        provenance: dict[str, str] | None = None,
        description: str | None = None,
    ) -> Dataset:
        """Replace the given metadata fields (``None`` leaves a field as it is); adds no version."""
        with self._lock:
            ds = self.get(dataset_id)
            if units is not None:
                ds.units = dict(units)
            if provenance is not None:
                ds.provenance = dict(provenance)
            if description is not None:
                ds.description = description
            self._save(ds)
            return ds

    def ref(self, dataset_id: str, version: str | None) -> DatasetRef:
        """A reference to one exact version (prefixes and ``None`` are resolved to the full hash)."""
        dv = self.resolve_version(dataset_id, version)
        return DatasetRef(dataset_id=dataset_id, version=dv.version)
