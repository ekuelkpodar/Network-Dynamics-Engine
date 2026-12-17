"""Engine E1, pair exchange: random pairs of agents redistribute a conserved quantity.

Executes :class:`~unde.spec.PairExchangeRule` specs.  There is no network: any
two agents can meet (substrate ``none``), and the number of agents is a
parameter of the model.

One trade picks two different agents uniformly at random and a fraction ε
uniform on [0, 1).  With saving fraction λ, agent i ends with
λ m_i + ε (1 - λ)(m_i + m_j) and agent j with the rest of the pair's total, so
the total is conserved and nobody goes below zero.  One step of the engine is
N trades (N agents); the time axis counts trades.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, PairExchangeRule
from .base import Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState

Floats = NDArray[np.float64]


@njit(cache=True, nogil=True)
def trade(m: Floats, i: int, j: int, eps: float, saving: float) -> None:
    """One trade between agents ``i`` and ``j``: ``i`` receives the fraction
    ``eps`` of what the two do not save."""
    pool = m[i] + m[j]
    mine = saving * m[i] + eps * (1.0 - saving) * pool
    m[i] = mine
    m[j] = pool - mine


@njit(cache=True, nogil=True)
def _trades(m: Floats, rng: NDArray[np.uint64], count: int, saving: float) -> None:
    n = m.size
    for _ in range(count):
        i = randint(rng, n)
        j = randint(rng, n - 1)
        if j >= i:
            j += 1
        trade(m, i, j, uniform(rng), saving)


def gini(m: Floats) -> float:
    """Gini coefficient: the mean absolute difference between two agents' holdings,
    divided by twice the mean holding (0 when all hold the same)."""
    x = np.sort(m)
    n = x.size
    return float(2.0 * np.dot(np.arange(1, n + 1), x) / (n * x.sum()) - (n + 1) / n)


class PairExchangeEngine(SteppedEngine):
    """Engine E1 for pair exchange (see the module docstring)."""

    code = "E1"
    #: 800 steps of N trades: with the default N = 500 the 4 x 10^5 trades of the source's Fig. 1
    default_max_steps = 800
    time_label = "Trades"
    threaded = True
    substrate_kinds = ("none",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, PairExchangeRule)
        agents = float(params[rule.agents])
        if agents != int(agents) or agents < 2:
            raise ValueError(f"{spec.id}: {rule.agents} must be a whole number, 2 or more")
        if not 0.0 <= float(params[rule.saving]) < 1.0:
            raise ValueError(f"{spec.id}: {rule.saving} must be at least 0 and below 1 "
                             "(at 1 nobody trades anything)")
        if not float(params[rule.mean]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.mean} must be greater than 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, PairExchangeRule)
        return {"n": int(float(params[rule.agents])), "mean": float(params[rule.mean]),
                "saving": float(params[rule.saving])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("spread (standard deviation / mean)", "Gini coefficient",
                "share holding less than half the mean", "largest holding / mean")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        state.data.update(m=np.full(c["n"], c["mean"], np.float64), trades=0,
                          rng=seed_state(np.uint64(state.seed)))

    def _row(self, state: SteppedState) -> list[float]:
        m = state.data["m"]
        mean = state.compiled.data["mean"]
        return [float(m.std() / mean), gini(m), float(np.count_nonzero(m < 0.5 * mean) / m.size),
                float(m.max() / mean)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        _trades(d["m"], d["rng"], c["n"], c["saving"])
        d["trades"] += c["n"]
        state.time = float(d["trades"])
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        m = d["m"]
        rows = np.asarray(state.rows, np.float64)
        late = rows[rows.shape[0] // 2:]  # the second half of the recorded steps
        return {"n_agents": int(m.size), "total": float(m.sum()), "smallest_holding": float(m.min()),
                "spread": float(m.std() / c["mean"]), "gini": gini(m),
                "late_mean_squared_spread": float((late[:, 0] ** 2).mean()),
                "late_mean_gini": float(late[:, 1].mean()),
                "late_mean_share_below_half_mean": float(late[:, 2].mean()),
                "trades": int(d["trades"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"holding": state.data["m"].copy()}
