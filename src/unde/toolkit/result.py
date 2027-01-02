"""One result record for every toolkit capability.

Every result carries the input digest, method, parameters, units, seed, solver controls,
errors, warnings, runtime and termination reason, together with the library provenance of
:func:`unde.run.results.provenance`. It is written as plain JSON so it can be read without
this package, and :func:`ToolResult.load` reads it back.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_VERSION = 1


def _jsonable(v: Any) -> Any:
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return _jsonable(v.tolist())
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_jsonable(x) for x in v]
    if isinstance(v, float) and not np.isfinite(v):
        return None if np.isnan(v) else ("inf" if v > 0 else "-inf")
    return v


def digest(obj: Any) -> str:
    """Stable SHA-256 (first 16 hex digits) of a JSON-serialisable input description."""
    text = json.dumps(_jsonable(obj), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@dataclass
class ToolResult:
    """What one toolkit computation did and found."""

    method: str
    parameters: dict[str, Any]
    units: dict[str, str] = field(default_factory=dict)
    seed: int | None = None
    solver: dict[str, Any] = field(default_factory=dict)
    values: dict[str, Any] = field(default_factory=dict)
    errors: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    termination: str = "completed"
    runtime_s: float = 0.0
    input_digest: str = ""
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.input_digest:
            self.input_digest = digest({"method": self.method, "parameters": self.parameters,
                                        "seed": self.seed, "solver": self.solver})

    def to_dict(self) -> dict[str, Any]:
        out = _jsonable(asdict(self))
        out["format_version"] = FORMAT_VERSION
        return dict(out)

    def save(self, path: str | Path, *, with_provenance: bool = True) -> Path:
        p = Path(path)
        if with_provenance and not self.provenance:
            from ..run.results import provenance

            self.provenance = provenance()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True))
        return p

    @classmethod
    def load(cls, path: str | Path) -> ToolResult:
        d = json.loads(Path(path).read_text())
        if d.pop("format_version", None) != FORMAT_VERSION:
            raise ValueError("unsupported toolkit result format")
        return cls(**d)


@contextmanager
def timed() -> Iterator[Callable[[], float]]:
    """``with timed() as elapsed: ...; elapsed()`` gives seconds since entry."""
    t0 = time.perf_counter()
    yield lambda: time.perf_counter() - t0


def rng(seed: int, stream: int = 0) -> np.random.Generator:
    """The repository's seed convention: PCG64 on SeedSequence([seed, stream])."""
    if seed < 0:
        raise ValueError("seed must be >= 0")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), int(stream)])))


def ensemble_rngs(seed: int, n: int, stream: int = 0) -> list[np.random.Generator]:
    """``n`` independent streams spawned from one seed (realisation i is reproducible alone)."""
    ss = np.random.SeedSequence([int(seed), int(stream)])
    return [np.random.Generator(np.random.PCG64(c)) for c in ss.spawn(n)]
