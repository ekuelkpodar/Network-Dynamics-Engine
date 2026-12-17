"""Simulation-based calibration (Talts, Betancourt, Simpson, Vehtari & Gelman 2018) and coverage.

For ``K`` datasets simulated at parameters drawn from the prior, a calibrated posterior
gives:

* ranks of the true value among ``L`` posterior draws that are uniform on ``0..L``
  (checked per parameter by a chi-square test on ``BINS`` equal bins);
* central ``x`` % intervals that contain the true value in ``x`` % of datasets.

Ties among draws are broken at random (seeded). With ``L = 99`` and 20 bins each bin
holds 5 rank values. :func:`binomial_region` gives the central region of
``Binomial(K, level)`` that a correct coverage count falls in with probability ``mass``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from .abc import weighted_quantile

FloatArray = NDArray[np.float64]

LEVELS: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95)
N_RANK_DRAWS = 99
BINS = 20
SBC_STREAM = 404


def rank_of(true: FloatArray, draws: FloatArray, rng: np.random.Generator) -> NDArray[np.int64]:
    """Rank (0..L) of each parameter's true value among ``L`` draws (``draws`` is ``(L, d)``)."""
    below = (draws < true[None, :]).sum(axis=0)
    ties = (draws == true[None, :]).sum(axis=0)
    extra = np.array([rng.integers(0, t + 1) if t else 0 for t in ties])
    return np.asarray(below + extra, np.int64)


def covered(true: FloatArray, draws: FloatArray, weights: FloatArray, levels: Sequence[float] = LEVELS
            ) -> dict[float, NDArray[np.bool_]]:
    """Whether each central interval (weighted quantiles of the draws) contains the true value, per parameter."""
    out: dict[float, NDArray[np.bool_]] = {}
    for lv in levels:
        a = 0.5 * (1.0 - lv)
        res = []
        for j in range(draws.shape[1]):
            lo, hi = weighted_quantile(draws[:, j], weights, [a, 1.0 - a])
            res.append(lo <= true[j] <= hi)
        out[lv] = np.asarray(res, bool)
    return out


def binomial_region(n: int, p: float, mass: float = 0.99) -> tuple[int, int]:
    """The central region ``[lo, hi]`` of ``Binomial(n, p)`` with at least ``mass`` probability."""
    a = 0.5 * (1.0 - mass)
    return int(stats.binom.ppf(a, n, p)), int(stats.binom.isf(a, n, p))


def chi2_uniform(ranks: NDArray[np.int64], n_draws: int, bins: int = BINS) -> tuple[float, float, list[int]]:
    """Chi-square statistic, p-value and histogram of ranks ``0..n_draws`` in ``bins`` equal bins."""
    if (n_draws + 1) % bins:
        raise ValueError(f"{n_draws + 1} rank values cannot be split into {bins} equal bins")
    h = np.bincount(np.asarray(ranks, np.int64) * bins // (n_draws + 1), minlength=bins)
    e = ranks.size / bins
    stat = float(((h - e) ** 2 / e).sum())
    return stat, float(stats.chi2.sf(stat, bins - 1)), [int(x) for x in h]


@dataclass
class SbcResult:
    """Ranks and coverage over ``K`` datasets for the parameters ``names``."""

    names: list[str]
    n_draws: int
    ranks: list[NDArray[np.int64]] = field(default_factory=list)
    cover: list[dict[float, NDArray[np.bool_]]] = field(default_factory=list)
    width_rel: list[FloatArray] = field(default_factory=list)

    def add(self, true: FloatArray, rank_draws: FloatArray, draws: FloatArray, weights: FloatArray,
            prior_width: FloatArray, rng: np.random.Generator) -> None:
        """Record one dataset: its true parameters, ``L`` rank draws and the (weighted) posterior draws."""
        self.ranks.append(rank_of(true, rank_draws, rng))
        self.cover.append(covered(true, draws, weights))
        w95 = []
        for j in range(draws.shape[1]):
            lo, hi = weighted_quantile(draws[:, j], weights, [0.025, 0.975])
            w95.append((hi - lo) / prior_width[j])
        self.width_rel.append(np.asarray(w95))

    @property
    def k(self) -> int:
        return len(self.ranks)

    def coverage(self, level: float) -> NDArray[np.int64]:
        return np.asarray(np.sum([c[level] for c in self.cover], axis=0), np.int64)

    def table(self) -> dict[str, Any]:
        """Per parameter: coverage counts at each level, the chi-square test and mean relative width."""
        r = np.vstack(self.ranks)
        out: dict[str, Any] = {"k": self.k, "n_rank_draws": self.n_draws, "bins": BINS, "parameters": {}}
        for j, n in enumerate(self.names):
            stat, p, hist = chi2_uniform(r[:, j], self.n_draws)
            out["parameters"][n] = {
                "coverage": {f"{int(lv * 100)}": int(self.coverage(lv)[j]) for lv in LEVELS},
                "chi2": stat, "chi2_p": p, "rank_histogram": hist,
                "mean_width_95_relative_to_prior": float(np.mean([w[j] for w in self.width_rel]))}
        return out


def gate(result: SbcResult, *, level: float = 0.9, mass: float = 0.99, p_min: float = 0.01) -> dict[str, Any]:
    """The WP-S4 gate per parameter: ``level`` coverage inside the ``mass`` binomial region and chi-square p >= p_min."""
    lo, hi = binomial_region(result.k, level, mass)
    t = result.table()
    per: dict[str, Any] = {}
    for n, row in t["parameters"].items():
        cov = row["coverage"][f"{int(level * 100)}"]
        per[n] = {"coverage": cov, "region": [lo, hi], "coverage_ok": lo <= cov <= hi, "chi2_p": row["chi2_p"],
                  "uniform_ok": row["chi2_p"] >= p_min}
        per[n]["passed"] = per[n]["coverage_ok"] and per[n]["uniform_ok"]
    return {"level": level, "mass": mass, "p_min": p_min, "k": result.k, "parameters": per,
            "passed": all(v["passed"] for v in per.values())}


__all__ = ["BINS", "LEVELS", "N_RANK_DRAWS", "SBC_STREAM", "SbcResult", "binomial_region", "chi2_uniform", "covered",
           "gate", "rank_of"]
