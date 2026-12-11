"""Result containers and their on-disk format.

A saved result is a directory holding ``manifest.json`` (configuration,
provenance, scalars and an index of arrays) and ``arrays.npz``.  Both can be
read without this package.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .config import RunConfig


def provenance(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Versions and platform needed to interpret or repeat a result."""

    def ver(pkg: str) -> str:
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return "unknown"

    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True,
            text=True, timeout=5, check=False,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        sha = ""
    import numba

    out: dict[str, Any] = {
        "unde": ver("unde"),
        "git_commit": sha or "unknown",
        "python": sys.version.split()[0],
        "numpy": ver("numpy"),
        "scipy": ver("scipy"),
        "numba": ver("numba"),
        "igraph": ver("igraph"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "threads": int(numba.get_num_threads()),
    }
    out.update(extra or {})
    return out


def _jsonable(v: Any) -> Any:
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_jsonable(x) for x in v]
    return v


def _save(path: str | Path, kind: str, manifest: dict[str, Any], arrays: dict[str, NDArray[Any]]) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    manifest = dict(manifest, kind=kind, format_version=1, arrays=sorted(arrays))
    (p / "manifest.json").write_text(json.dumps(_jsonable(manifest), indent=2, allow_nan=True))
    np.savez_compressed(p / "arrays.npz", **arrays)  # type: ignore[arg-type]
    return p


def _flatten(prefix: str, d: dict[str, Any] | None) -> dict[str, NDArray[Any]]:
    return {f"{prefix}/{k}": np.asarray(v) for k, v in (d or {}).items()}


def _unflatten(npz: Any, prefix: str) -> dict[str, NDArray[Any]]:
    start = prefix + "/"
    return {k[len(start):]: npz[k] for k in npz.files if k.startswith(start)}


@dataclass
class RunResult:
    """One realisation."""

    config: RunConfig
    provenance: dict[str, Any]
    stop_reason: str
    t: NDArray[np.float64]
    series: dict[str, NDArray[Any]] = field(default_factory=dict)
    node: dict[str, NDArray[Any]] = field(default_factory=dict)
    events: dict[str, NDArray[Any]] = field(default_factory=dict)
    scalars: dict[str, Any] = field(default_factory=dict)

    def observe(self, name: str) -> Any:
        """Evaluate a registered observable on this result."""
        from ..observables import evaluate

        return evaluate(name, self)

    def save(self, path: str | Path) -> Path:
        arrays = {"t": self.t, **_flatten("series", self.series), **_flatten("node", self.node),
                  **_flatten("events", self.events)}
        manifest = {"config": self.config.model_dump(), "provenance": self.provenance,
                    "stop_reason": self.stop_reason, "scalars": self.scalars}
        return _save(path, "run", manifest, arrays)

    @classmethod
    def load(cls, path: str | Path) -> RunResult:
        p = Path(path)
        m = json.loads((p / "manifest.json").read_text())
        with np.load(p / "arrays.npz") as z:
            return cls(
                config=RunConfig(**m["config"]), provenance=m["provenance"],
                stop_reason=m["stop_reason"], t=z["t"], series=_unflatten(z, "series"),
                node=_unflatten(z, "node"), events=_unflatten(z, "events"), scalars=m["scalars"],
            )

    def __repr__(self) -> str:
        s = ", ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}" for k, v in self.scalars.items())
        return f"RunResult({self.config.model}, stop={self.stop_reason}, {s})"


@dataclass
class EnsembleResult:
    """Many realisations: distributions, not one trajectory."""

    config: RunConfig
    provenance: dict[str, Any]
    seeds: NDArray[np.uint64]
    stop_reasons: NDArray[np.str_]
    scalars: dict[str, NDArray[Any]]
    t: NDArray[np.float64] | None = None
    series: dict[str, NDArray[Any]] = field(default_factory=dict)
    node: dict[str, NDArray[Any]] = field(default_factory=dict)
    aggregate: dict[str, NDArray[Any]] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.seeds.size)

    def summary(self) -> dict[str, dict[str, float]]:
        """Mean, standard error, min, median and max of every scalar."""
        out = {}
        for k, v in self.scalars.items():
            x = np.asarray(v, np.float64)
            sem = float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else float("nan")
            out[k] = {"mean": float(x.mean()), "sem": sem, "min": float(x.min()),
                      "median": float(np.median(x)), "max": float(x.max())}
        return out

    def ccdf(self, name: str = "cascade_size") -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Complementary CDF of a scalar: values x and P(X >= x)."""
        x = np.sort(np.asarray(self.scalars[name], np.float64))
        vals, first = np.unique(x, return_index=True)
        return vals, 1.0 - first / x.size

    def save(self, path: str | Path) -> Path:
        arrays = {"seeds": self.seeds, **_flatten("scalars", self.scalars),
                  **_flatten("series", self.series), **_flatten("node", self.node),
                  **_flatten("aggregate", self.aggregate)}
        if self.t is not None:
            arrays["t"] = self.t
        manifest = {"config": self.config.model_dump(), "provenance": self.provenance,
                    "stop_reasons": self.stop_reasons.tolist(), "summary": self.summary()}
        return _save(path, "ensemble", manifest, arrays)

    @classmethod
    def load(cls, path: str | Path) -> EnsembleResult:
        p = Path(path)
        m = json.loads((p / "manifest.json").read_text())
        with np.load(p / "arrays.npz") as z:
            return cls(
                config=RunConfig(**m["config"]), provenance=m["provenance"], seeds=z["seeds"],
                stop_reasons=np.asarray(m["stop_reasons"]), scalars=_unflatten(z, "scalars"),
                t=z["t"] if "t" in z.files else None, series=_unflatten(z, "series"),
                node=_unflatten(z, "node"), aggregate=_unflatten(z, "aggregate"),
            )

    def __repr__(self) -> str:
        parts = ", ".join(f"{k}={v['mean']:.6g}±{v['sem']:.2g}" for k, v in self.summary().items())
        return f"EnsembleResult({self.config.model}, n={self.n}, {parts})"
