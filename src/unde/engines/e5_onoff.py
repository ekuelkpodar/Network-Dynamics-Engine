"""Engine E5, aggregate of ON/OFF sources with heavy-tailed periods
(W. Willinger, M. S. Taqqu, R. Sherman and D. V. Wilson, SIGCOMM '95, the
conference version of IEEE/ACM Trans. Networking 5 (1997)).

Executes :class:`~unde.spec.OnOffAggregationRule` with no network.  Each
of M sources has a reward sequence that is 1 in ON-periods and 0 in
OFF-periods.  Period lengths are discrete Pareto, P(U >= u) = u^(-alpha).
In the idealized model of Sec. II each period is ON with probability 1/2
independently; in the alternating variant (used for Fig. 7, Sec. IV) ON
and OFF strictly alternate.  The first period of every source ends at
S_0 with P(S_0 = u) = P(U >= u + 1) / E(U), so the load is stationary
from the start.  Each step is one block of b slots, and the row records
the block's load W*_(M,b)(j) and its fluctuation scaled as in Theorem 1.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import zeta

from ..analytic_onoff import (
    onoff_block_variance,
    onoff_hurst,
    onoff_mean_period,
    onoff_sigma2_limit,
    onoff_sigma2_printed,
    onoff_variance_time_slope,
)
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, OnOffAggregationRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

MAX_SOURCES = 200_000
MAX_BLOCK = 100_000
TABLE = 1 << 18  # exact inverse-CDF table for S_0 up to this length
CAP = float(2**60)


def _delay_table(alpha: float) -> NDArray[np.float64]:
    """P(S_0 >= k) for k = 0..TABLE (decreasing from 1)."""
    k = np.arange(TABLE + 1, dtype=float)
    return np.asarray(zeta(alpha, k + 1.0) / zeta(alpha), dtype=float)


class OnOffAggregationEngine(SteppedEngine):
    """Engine E5 for superposed ON/OFF sources (see the module docstring)."""

    code = "E5"
    default_max_steps = 1000
    substrate_kinds = ("none",)
    time_label = "Block"

    def _values(self, params: dict[str, Any], rule: OnOffAggregationRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in ("sources", "alpha", "block")}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, OnOffAggregationRule)
        v = self._values(params, rule)
        if v["sources"] != int(v["sources"]) or not 1 <= v["sources"] <= MAX_SOURCES:
            raise ValueError(f"{spec.id}: {rule.sources_param} must be a whole number from 1 to {MAX_SOURCES}")
        if v["block"] != int(v["block"]) or not 1 <= v["block"] <= MAX_BLOCK:
            raise ValueError(f"{spec.id}: {rule.block_param} must be a whole number from 1 to {MAX_BLOCK}")
        if not 1.0 < v["alpha"] <= 3.0:
            raise ValueError(f"{spec.id}: {rule.alpha_param} must be above 1 (a finite mean period) and at "
                             "most 3")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, OnOffAggregationRule)
        v = self._values(params, rule)
        a = v["alpha"]
        return {**v, "M": int(v["sources"]), "B": int(v["block"]), "alternating": rule.alternating,
                "H": onoff_hurst(a), "delay": _delay_table(a)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("block load", "scaled fluctuation", "sources ON")

    def _periods(self, rng: np.random.Generator, n: int, alpha: float) -> NDArray[np.int64]:
        v = 1.0 - rng.random(n)  # in (0, 1]
        return np.minimum(np.floor(v ** (-1.0 / alpha)), CAP).astype(np.int64)

    def _first(self, rng: np.random.Generator, n: int, alpha: float, table: NDArray[np.float64]) -> NDArray[np.int64]:
        """S_0 + 1 slots left in the first period (slots 0..S_0)."""
        p = 1.0 - rng.random(n)  # P(S_0 >= k) = p, solve for the largest k
        k = np.searchsorted(-table, -p, side="right") - 1  # largest k with table[k] >= p
        s0 = k.astype(float)
        beyond = k >= TABLE
        if np.any(beyond):  # tail: P(S_0 >= k) ~ k^(1-alpha) / ((alpha-1) zeta(alpha))
            s0[beyond] = np.floor(((alpha - 1.0) * zeta(alpha) * p[beyond]) ** (-1.0 / (alpha - 1.0)))
        return np.asarray(np.minimum(s0, CAP).astype(np.int64) + 1, dtype=np.int64)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 457])))
        m = c["M"]
        on = rng.random(m) < 0.5
        rem = self._first(rng, m, c["alpha"], c["delay"])
        state.data.update(rng=rng, on=on, rem=rem, load=0.0, loads=[])

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        if not d["loads"]:
            return [float("nan"), float("nan"), float(d["on"].sum())]
        w = d["load"]
        z = (w - c["B"] * c["M"] / 2.0) / (c["B"] ** c["H"] * np.sqrt(c["M"]))
        return [w, float(z), float(d["on"].sum())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        b, rng, on, rem = c["B"], d["rng"], d["on"], d["rem"]
        load = 0
        left = np.full(len(rem), b, dtype=np.int64)
        idx = np.arange(len(rem))
        while idx.size:
            take = np.minimum(rem[idx], left[idx])
            load += int(take[on[idx]].sum())
            left[idx] -= take
            rem[idx] -= take
            ended = idx[rem[idx] == 0]
            if ended.size:
                rem[ended] = self._periods(rng, ended.size, c["alpha"])
                on[ended] = ~on[ended] if c["alternating"] else rng.random(ended.size) < 0.5
            idx = idx[left[idx] > 0]
        d["load"] = float(load)
        d["loads"].append(float(load))
        state.time = float(state.step + 1)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        a, b, m = c["alpha"], c["B"], c["M"]
        out: dict[str, Any] = {
            "hurst": c["H"], "mean_period": onoff_mean_period(a), "mean_load": b * m / 2.0,
        }
        if a < 2:
            out["sigma2_printed"] = onoff_sigma2_printed(a)
            out["sigma2_limit"] = onoff_sigma2_limit(a)
        if not c["alternating"] and b <= 20_000:
            v1, v2 = onoff_block_variance(b, a, m), onoff_block_variance(2 * b, a, m)
            out["block_variance"] = v1
            out["block_autocorrelation_1"] = (v2 - 2.0 * v1) / (2.0 * v1)
        x = np.array(d["loads"])
        if len(x) >= 2:
            out["sample_mean_load"] = float(x.mean())
            out["sample_block_variance"] = float(x.var())
        if len(x) >= 64:
            out["sample_block_autocorrelation_1"] = float(np.corrcoef(x[1:], x[:-1])[0, 1])
            slope = onoff_variance_time_slope(x)
            out["variance_time_slope"] = slope
            out["sample_hurst"] = 1.0 + slope / 2.0
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
