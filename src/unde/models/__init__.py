"""The model catalogue: registry rows joined with their implemented specs."""

from __future__ import annotations

from ..registry import RegistryRow, load_registry
from ..spec import ModelSpec
from .catalogue import BLOCKED, SPECS

_BY_ID = {s.id: s for s in SPECS}


def get(name: str) -> ModelSpec:
    """Find an implemented model by registry ID or name (case-insensitive)."""
    key = name.strip().lower()
    for s in SPECS:
        if s.id.lower() == key or s.name.lower() == key:
            return s
    try:
        row = load_registry().find(name)
    except KeyError:
        raise KeyError(f"no model called {name!r}") from None
    reason = BLOCKED.get(row.id, "not started")
    raise KeyError(f"{row.id} {row.name} is in the registry but not implemented ({reason})")


def implemented() -> tuple[ModelSpec, ...]:
    return SPECS


def search(
    text: str = "", *, family: str | None = None, engine: str | None = None,
    substrate: str | None = None, domain: str | None = None, implemented_only: bool = False,
) -> list[RegistryRow]:
    """Search all registry rows.  ``family`` matches the family letter or name."""
    out = []
    t = text.lower()
    for m in load_registry().models:
        if t and t not in m.name.lower() and t not in m.mechanism.lower() and t != m.id.lower():
            continue
        if family and not (m.family.lower().startswith(family.lower()) or family.lower() in m.family.lower()):
            continue
        if engine and m.engine != engine:
            continue
        if substrate and substrate not in m.claimed_substrates:
            continue
        if domain and domain.lower() not in [d.lower() for d in m.domains]:
            continue
        if implemented_only and m.id not in _BY_ID:
            continue
        out.append(m)
    return out


__all__ = ["BLOCKED", "SPECS", "get", "implemented", "search"]
