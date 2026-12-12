"""A directory of saved results.

Each result is a sub-directory holding the files written by
``RunResult.save`` / ``EnsembleResult.save`` plus ``meta.json`` (name, date,
model, network).  Everything is plain JSON and NumPy ``.npz``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .results import EnsembleResult, RunResult

_ID = re.compile(r"^[0-9a-f]{12}$")


def default_root() -> Path:
    """``$UNDE_DATA_DIR/results``, or ``~/.unde/results``."""
    base = os.environ.get("UNDE_DATA_DIR")
    return (Path(base) if base else Path.home() / ".unde") / "results"


class ResultStore:
    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root is not None else default_root()

    def _dir(self, key: str) -> Path:
        if not _ID.match(key):
            raise KeyError(key)
        d = self.root / key
        if not (d / "meta.json").is_file():
            raise KeyError(key)
        return d

    def save(self, result: RunResult | EnsembleResult, *, name: str = "", model_name: str = "",
             network: str = "", n_nodes: int | None = None) -> dict[str, Any]:
        """Store a result; returns its metadata (with the new ``id``)."""
        key = uuid.uuid4().hex[:12]
        d = self.root / key
        result.save(d)
        cfg = result.config
        kind = "ensemble" if isinstance(result, EnsembleResult) else "single"
        meta: dict[str, Any] = {
            "id": key, "name": name, "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "kind": kind, "model": cfg.model, "model_name": model_name, "variant": cfg.variant,
            "network": network, "n_nodes": n_nodes, "params": cfg.params, "seed": cfg.seed,
            "n_realisations": result.n if isinstance(result, EnsembleResult) else 1,
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        return meta

    def meta(self, key: str) -> dict[str, Any]:
        out: dict[str, Any] = json.loads((self._dir(key) / "meta.json").read_text())
        return out

    def list(self) -> list[dict[str, Any]]:
        """Metadata of every stored result, newest first."""
        out = []
        if self.root.is_dir():
            for d in self.root.iterdir():
                if _ID.match(d.name) and (d / "meta.json").is_file():
                    try:
                        out.append(json.loads((d / "meta.json").read_text()))
                    except (OSError, json.JSONDecodeError):
                        continue
        return sorted(out, key=lambda m: m.get("created", ""), reverse=True)

    def load(self, key: str) -> RunResult | EnsembleResult:
        d = self._dir(key)
        if self.meta(key)["kind"] == "ensemble":
            return EnsembleResult.load(d)
        return RunResult.load(d)

    def rename(self, key: str, name: str) -> dict[str, Any]:
        meta = self.meta(key)
        meta["name"] = name
        (self._dir(key) / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        return meta

    def delete(self, key: str) -> None:
        shutil.rmtree(self._dir(key))
