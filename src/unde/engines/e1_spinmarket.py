"""Engine E1, the spin model of markets (Bornholdt 2001).

Executes :class:`~unde.spec.SpinMarketRule` on a static network.  Every
node i holds a spin S_i = +1 (buyer) or -1 (seller) and a strategy spin
C_i = +1 (fundamentalist) or -1 (chartist).  Sites are updated one at a
time in random order (random serial heat bath): S_i becomes +1 with
probability 1 / (1 + exp(-2 h_i / T)), where

    h_i = J sum_{j neighbour of i} S_j - alpha C_i M,   M = (1/N) sum_j S_j,

and then C_i flips if alpha S_i C_i sum_j S_j < 0, so that a trader in the
majority becomes a fundamentalist and one in the minority a chartist
(Eqs. 1 to 3).  The 'instant' strategy is Eq. (4), where the global term is
-alpha S_i |M|.
One step is a sweep of N single-site updates.  The return is
ln|M(t)| - ln|M(t - 1)| between sweeps.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SpinMarketRule
from .base import Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState


@njit(cache=True)
def market_sweep(s, c, total, indptr, indices, j, alpha, beta, instant, rng):  # type: ignore[no-untyped-def]
    """N random serial heat-bath updates; returns the new sum of spins."""
    n = s.shape[0]
    for _ in range(n):
        i = randint(rng, n)
        loc = 0
        for p in range(indptr[i], indptr[i + 1]):
            loc += s[indices[p]]
        if instant:
            h = j * loc - alpha * s[i] * abs(total) / n
        else:
            h = j * loc - alpha * c[i] * total / n
        new = 1 if uniform(rng) < 1.0 / (1.0 + math.exp(-2.0 * beta * h)) else -1
        total += new - s[i]
        s[i] = new
        if not instant and alpha * s[i] * c[i] * total < 0:
            c[i] = -c[i]
    return total


@njit(cache=True)
def _start(s, c, rng):  # type: ignore[no-untyped-def]
    for i in range(s.shape[0]):
        s[i] = 1 if uniform(rng) < 0.5 else -1
        c[i] = 1 if uniform(rng) < 0.5 else -1


class SpinMarketEngine(SteppedEngine):
    """Engine E1 for the spin model of markets (see the module docstring)."""

    code = "E1"
    default_max_steps = 10_000
    time_label = "Sweep"
    substrate_kinds = ("static",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SpinMarketRule)
        if not float(params[rule.temperature_param]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.temperature_param} must be positive")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, SpinMarketRule)
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights")
        return {"indptr": np.asarray(graph.indptr, np.int64), "indices": np.asarray(graph.indices, np.int64),
                "j": float(params[rule.coupling_param]), "alpha": float(params[rule.global_param]),
                "beta": 1.0 / float(params[rule.temperature_param]), "instant": rule.strategy == "instant"}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("magnetization", "return", "chartist fraction")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.graph.n_nodes
        rng = seed_state(np.uint64(state.seed))
        s = np.empty(n, np.int64)
        c = np.empty(n, np.int64)
        _start(s, c, rng)
        state.data.update(rng=rng, s=s, c=c, total=int(s.sum()), ret=0.0, mags=[], rets=[], chart=[])

    def _chartists(self, state: SteppedState) -> float:
        d = state.data
        if state.compiled.data["instant"]:
            return float(np.mean(d["s"] * d["total"] < 0))
        return float(np.mean(d["c"] < 0))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [d["total"] / d["s"].size, d["ret"], self._chartists(state)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        before = d["total"]
        d["total"] = int(market_sweep(d["s"], d["c"], before, c["indptr"], c["indices"], c["j"],
                                      c["alpha"], c["beta"], c["instant"], d["rng"]))
        d["ret"] = math.log(abs(d["total"]) / abs(before)) if before and d["total"] else 0.0
        d["mags"].append(d["total"] / d["s"].size)
        d["rets"].append(d["ret"])
        d["chart"].append(self._chartists(state))
        state.time = float(state.step + 1)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        m = np.abs(np.asarray(d["mags"]))
        r = np.asarray(d["rets"])
        kurt = float(np.mean((r - r.mean()) ** 4) / r.var() ** 2) if r.size > 1 and r.var() > 0 else 0.0
        return {"sweeps": int(m.size), "mean_abs_magnetization": float(m.mean()) if m.size else 0.0,
                "magnetization": d["total"] / d["s"].size, "return_kurtosis": kurt,
                "chartist_fraction": self._chartists(state)}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"magnetization": np.asarray(d["mags"]), "return": np.asarray(d["rets"]),
                "chartists": np.asarray(d["chart"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"spin": state.data["s"].copy(), "strategy": state.data["c"].copy()}
