"""Fingerprints of stored network datasets, cached by dataset version and settings."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .. import storage
from ..datasets import DatasetStore
from ..schemas import FINGERPRINT_VERSION, StructureFingerprint
from .fingerprint import compute_fingerprint

#: options of compute_fingerprint that a caller of the API or CLI may set
SETTING_KEYS = ("seed", "n_null", "n_boot", "n_sources", "graphlet_budget", "backend")


def cache_key(settings: dict[str, Any]) -> str:
    body = json.dumps({"fingerprint_version": FINGERPRINT_VERSION, **settings}, sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def dataset_fingerprint(store: DatasetStore, root: Path, dataset_id: str, version: str | None = None,
                        **settings: Any) -> tuple[StructureFingerprint, str, bool]:
    """The fingerprint of a network dataset version: (fingerprint, full version, read from cache).

    Raises ``ValueError`` when the dataset is not a network. A cached file that does not parse
    as a current fingerprint is recomputed and replaced.
    """
    bad = set(settings) - set(SETTING_KEYS)
    if bad:
        raise ValueError(f"unknown fingerprint settings {sorted(bad)}; allowed: {list(SETTING_KEYS)}")
    storage.check_id(dataset_id, "dataset id")
    ver = store.resolve_version(dataset_id, version).version
    path = root / "fingerprints" / f"{ver}-{cache_key(settings)}.json"
    if path.exists():
        try:
            fp = StructureFingerprint.model_validate(storage.read_json(path))
            if fp.fingerprint_version == FINGERPRINT_VERSION:
                return fp, ver, True
        except (ValidationError, ValueError):
            pass
    data = store.load(dataset_id, ver)
    if data.kind != "network" or data.graph is None:
        raise ValueError(f"dataset {dataset_id!r} is a {data.kind}, not a network: a structure fingerprint "
                         "needs a graph (edge list, GraphML, GEXF or GML)")
    fp = compute_fingerprint(data.graph, **settings)
    storage.atomic_write_json(path, fp)
    return fp, ver, False
