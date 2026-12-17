"""Independent priors for likelihood-free inference: uniform or log-uniform per parameter.

The default prior of a parameter is uniform over the calibration adapter's search
bounds, whose origin (UNDE ParamSpec, data-derived, user option) is recorded with it.
Every method works in the prior's **unit space** ``u in [0, 1]^d`` (the CDF of each
marginal), so a log-uniform parameter is uniform in ``log`` and every bound is the
unit cube.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
Dist = Literal["uniform", "log-uniform"]


@dataclass(frozen=True)
class Marginal:
    """One parameter's prior: ``dist`` on ``[low, high]``, and where it came from."""

    name: str
    low: float
    high: float
    dist: Dist = "uniform"
    origin: str = ""

    def __post_init__(self) -> None:
        if not (np.isfinite(self.low) and np.isfinite(self.high)) or not self.low < self.high:
            raise ValueError(f"prior of {self.name!r}: low and high must be finite with low < high")
        if self.dist not in ("uniform", "log-uniform"):
            raise ValueError(f"prior of {self.name!r}: dist must be uniform or log-uniform")
        if self.dist == "log-uniform" and self.low <= 0:
            raise ValueError(f"prior of {self.name!r}: a log-uniform prior needs low > 0")

    def to_unit(self, x: FloatArray) -> FloatArray:
        if self.dist == "log-uniform":
            return np.asarray((np.log(x) - np.log(self.low)) / (np.log(self.high) - np.log(self.low)), np.float64)
        return np.asarray((x - self.low) / (self.high - self.low), np.float64)

    def from_unit(self, u: FloatArray) -> FloatArray:
        if self.dist == "log-uniform":
            return np.asarray(np.exp(np.log(self.low) + u * (np.log(self.high) - np.log(self.low))), np.float64)
        return np.asarray(self.low + u * (self.high - self.low), np.float64)

    def width_95(self) -> float:
        """Width of the central 95 % prior interval (natural scale)."""
        lo, hi = self.from_unit(np.array([0.025, 0.975]))
        return float(hi - lo)


@dataclass(frozen=True)
class Prior:
    """Independent marginals, in a fixed parameter order."""

    marginals: tuple[Marginal, ...]

    @property
    def names(self) -> list[str]:
        return [m.name for m in self.marginals]

    @property
    def dim(self) -> int:
        return len(self.marginals)

    def sample_unit(self, rng: np.random.Generator, n: int) -> FloatArray:
        return np.asarray(rng.uniform(0.0, 1.0, size=(n, self.dim)), np.float64)

    def to_unit(self, theta: FloatArray) -> FloatArray:
        th = np.atleast_2d(np.asarray(theta, np.float64))
        return np.column_stack([m.to_unit(th[:, j]) for j, m in enumerate(self.marginals)])

    def from_unit(self, u: FloatArray) -> FloatArray:
        ua = np.atleast_2d(np.asarray(u, np.float64))
        return np.column_stack([m.from_unit(ua[:, j]) for j, m in enumerate(self.marginals)])

    def inside_unit(self, u: FloatArray) -> NDArray[np.bool_]:
        ua = np.atleast_2d(np.asarray(u, np.float64))
        return np.asarray(np.all((ua >= 0.0) & (ua <= 1.0), axis=1))

    def to_dict(self) -> dict[str, Any]:
        return {m.name: {"dist": m.dist, "low": m.low, "high": m.high, "origin": m.origin} for m in self.marginals}

    def as_dict(self, row: Sequence[float] | FloatArray) -> dict[str, float]:
        return {m.name: float(v) for m, v in zip(self.marginals, row, strict=True)}


def prior_from_bounds(names: Sequence[str], bounds: Mapping[str, tuple[float, float]],
                      origins: Mapping[str, str] | None = None,
                      overrides: Mapping[str, Any] | None = None) -> Prior:
    """Uniform priors over ``bounds`` (named in ``names``), changed by ``overrides``.

    ``overrides`` maps a parameter to ``{"dist": "uniform" | "log-uniform", "low": .., "high": ..}``
    (``dist`` alone keeps the bounds).
    """
    overrides = dict(overrides or {})
    unknown = set(overrides) - set(names)
    if unknown:
        raise ValueError(f"prior given for unknown parameter(s) {sorted(unknown)}; the model has {list(names)}")
    out = []
    for n in names:
        lo, hi = bounds[n]
        origin = f"uniform over the search bounds ({(origins or {}).get(n, 'model')})"
        dist: Dist = "uniform"
        ov = overrides.get(n)
        if ov is not None:
            if not isinstance(ov, Mapping) or set(ov) - {"dist", "low", "high"}:
                raise ValueError(f"prior of {n!r} must be {{dist, low, high}}")
            d = ov.get("dist", "uniform")
            if d not in ("uniform", "log-uniform"):
                raise ValueError(f"prior of {n!r}: dist must be uniform or log-uniform")
            dist = d
            for k in ("low", "high"):
                v = ov.get(k)
                if v is not None and (isinstance(v, bool) or not isinstance(v, int | float)):
                    raise ValueError(f"prior of {n!r}: {k} must be a number")
            lo = float(ov.get("low", lo))
            hi = float(ov.get("high", hi))
            origin = "user option"
        out.append(Marginal(n, float(lo), float(hi), dist, origin))
    return Prior(tuple(out))


__all__ = ["Marginal", "Prior", "prior_from_bounds"]
