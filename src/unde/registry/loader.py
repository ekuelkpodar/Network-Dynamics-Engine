"""Load the registry workbook into typed tables.

The workbook is the source of truth and is never written: it is opened
read-only and this module has no save path.  Formula cells are read as the
values cached in the file; counts that the workbook computes with formulas
(models per engine, per family) are recomputed here from the Registry tab.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict

SUBSTRATE_COLUMNS = {
    "Static graph": "static",
    "Temporal": "temporal",
    "Multilayer": "multilayer",
    "Higher-order": "higher-order",
    "Adaptive": "adaptive",
}


class RegistryRow(BaseModel):
    """One row of the Registry tab."""

    model_config = ConfigDict(frozen=True)
    id: str
    name: str
    family: str
    engine: str
    build_wave: int
    draft_priority_rank: int | None
    status: str
    mechanism: str
    draft_entry: str
    absorbs: str
    source: str
    state_type: str
    time: str
    randomness: str
    key_parameters: str
    claimed_substrates: tuple[str, ...]
    substrate_confidence: str
    domains: tuple[str, ...]
    known_library: str
    description_check: str
    priority_score: float | None
    interaction_order: str
    scale_coupling: str
    causal_measure: str


@dataclass(frozen=True)
class Registry:
    """All tabs of the workbook."""

    path: Path
    sha256: str
    models: tuple[RegistryRow, ...]
    engines: tuple[dict[str, Any], ...]
    families: tuple[dict[str, Any], ...]
    relations: tuple[dict[str, Any], ...]
    aliases: tuple[dict[str, Any], ...]
    reclassified: tuple[dict[str, Any], ...]
    methods: tuple[dict[str, Any], ...]
    problems: tuple[dict[str, Any], ...]
    concepts: tuple[dict[str, Any], ...]

    def get(self, model_id: str) -> RegistryRow:
        for m in self.models:
            if m.id == model_id:
                return m
        raise KeyError(model_id)

    def find(self, name: str) -> RegistryRow:
        """Look a model up by ID or by exact (case-insensitive) name."""
        key = name.strip().lower()
        for m in self.models:
            if m.id.lower() == key or m.name.lower() == key:
                return m
        raise KeyError(f"no registry model called {name!r}")


def default_path() -> Path:
    """The bundled workbook, or the file named by ``UNDE_REGISTRY``."""
    env = os.environ.get("UNDE_REGISTRY")
    if env:
        return Path(env)
    return Path(__file__).parent / "data" / "Propagation model registry.xlsx"


def _text(v: Any) -> str:
    return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).strip()


def _records(df: pd.DataFrame) -> tuple[dict[str, Any], ...]:
    df = df.dropna(how="all")
    out = []
    for rec in df.to_dict(orient="records"):
        out.append({str(k): _text(v) for k, v in rec.items() if not str(k).startswith("Unnamed")})
    return tuple(out)


def _split(v: Any) -> tuple[str, ...]:
    return tuple(p.strip() for p in _text(v).split(",") if p.strip())


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(f) else f


def load_registry(path: str | Path | None = None) -> Registry:
    """Read the workbook.  Results are cached per path and modification time."""
    p = Path(path) if path is not None else default_path()
    return _load(str(p), p.stat().st_mtime_ns)


@lru_cache(maxsize=4)
def _load(path: str, _mtime: int) -> Registry:
    p = Path(path)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    sheets = pd.read_excel(p, sheet_name=None, engine="openpyxl", keep_default_na=False, na_values=[""])
    reg = sheets["Registry"].dropna(subset=["ID"])
    rows = []
    for r in reg.to_dict(orient="records"):
        rank = _num(r.get("Draft priority rank"))
        rows.append(
            RegistryRow(
                id=_text(r["ID"]),
                name=_text(r["Model"]),
                family=_text(r["Family"]),
                engine=_text(r["Engine"]),
                build_wave=int(r["Build wave"]),
                draft_priority_rank=None if rank is None else int(rank),
                status=_text(r["Status"]),
                mechanism=_text(r["Mechanism"]),
                draft_entry=_text(r["Draft entry"]),
                absorbs=_text(r["Absorbs"]),
                source=_text(r["Source"]),
                state_type=_text(r["State type"]),
                time=_text(r["Time"]),
                randomness=_text(r["Randomness"]),
                key_parameters=_text(r["Key parameters"]),
                claimed_substrates=tuple(
                    name for col, name in SUBSTRATE_COLUMNS.items() if _text(r[col]) == "Yes"
                ),
                substrate_confidence=_text(r["Substrate confidence"]),
                domains=_split(r["Domains"]),
                known_library=_text(r["Known library"]),
                description_check=_text(r["Description check"]),
                priority_score=_num(r.get("Priority score")),
                interaction_order=_text(r.get("Interaction order")),
                scale_coupling=_text(r.get("Scale coupling")),
                causal_measure=_text(r.get("Causal measure")),
            )
        )
    ids = [m.id for m in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("registry IDs are not unique")
    engines = []
    for e in _records(sheets["Engines"]):
        e = dict(e)
        e["Models"] = sum(1 for m in rows if m.engine == e["Code"])
        engines.append(e)
    families = []
    for f in _records(sheets["Families"]):
        f = dict(f)
        f["Models"] = sum(1 for m in rows if m.family == f["Family"])
        families.append(f)
    return Registry(
        path=p,
        sha256=digest,
        models=tuple(rows),
        engines=tuple(engines),
        families=tuple(families),
        relations=_records(sheets["Relations"]),
        aliases=_records(sheets["Aliases"]),
        reclassified=_records(sheets["Reclassified"]),
        methods=_records(sheets["Methods"]),
        problems=_records(sheets["Problems"]),
        concepts=_records(sheets["Concepts"]),
    )
