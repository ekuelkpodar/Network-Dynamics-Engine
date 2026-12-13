"""Engine E10, clusters of a random graph that act together.

Executes :class:`~unde.spec.ClusterDemandRule`.  There is no input network:
in every period the engine draws a random graph in which each pair of agents
is linked with the same probability, finds its connected clusters and lets
each cluster, as one, take the value +1, -1 or 0.  One step is one period.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ClusterDemandRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

#: below this number of pairs every pair is drawn on its own; above it the number of
#: links is drawn first and then that many different pairs
_ALL_PAIRS = 2_000_000


def random_pairs(n: int, p: float, rng: np.random.Generator) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The links of a random graph on ``n`` nodes in which each of the
    n (n - 1) / 2 pairs is linked independently with probability ``p``.
    Returns the two ends (i > j) of every link."""
    total = n * (n - 1) // 2
    if total <= _ALL_PAIRS:
        k = np.flatnonzero(rng.random(total) < p).astype(np.int64)
    else:
        m = int(rng.binomial(total, p))
        k = np.asarray(rng.choice(total, size=m, replace=False, shuffle=False), np.int64)
    # pair number k = i (i - 1) / 2 + j with 0 <= j < i
    i = ((1.0 + np.sqrt(1.0 + 8.0 * k.astype(np.float64))) / 2.0).astype(np.int64)
    i -= i * (i - 1) // 2 > k           # the square root can be off by one for large k
    i += i * (i + 1) // 2 <= k
    return i, k - i * (i - 1) // 2


@njit(cache=True, nogil=True)
def cluster_sizes(n, u, v):  # type: ignore[no-untyped-def]
    """Sizes of the connected clusters of the graph with links (u[e], v[e]), by
    union-find.  Clusters are listed in the order of their lowest-numbered node."""
    parent = np.arange(n)
    for e in range(u.shape[0]):
        a, b = u[e], v[e]
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        if a < b:
            parent[b] = a
        elif b < a:
            parent[a] = b
    size = np.zeros(n, np.int64)
    for x in range(n):
        r = x
        while parent[r] != r:
            r = parent[r]
        size[r] += 1
    return size[size > 0]


class ClusterDemandEngine(SteppedEngine):
    """Engine E10 for :class:`~unde.spec.ClusterDemandRule`."""

    code = "E10"
    default_max_steps = 10_000_000
    time_label = "Period"
    substrate_kinds = ("none",)
    needs_max_time = True
    threaded = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ClusterDemandRule)
        n = float(params[rule.agents])
        if n != int(n):
            raise ValueError(f"{spec.id}: the number of agents must be a whole number")
        if float(params[rule.coordination]) > n:
            raise ValueError(f"{spec.id}: the link probability c / N cannot exceed 1")
        if float(params[rule.orders]) > n:
            raise ValueError(f"{spec.id}: no more agents can trade than there are "
                             "(the chance of buying, N_order / (2 N), cannot exceed 1/2)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        n = int(params[rule.agents])
        return {"n": n, "p": float(params[rule.coordination]) / n,
                "a": float(params[rule.orders]) / (2.0 * n), "depth": float(params[rule.depth])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("price", "excess demand", "agents trading", "largest cluster")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        state.data.update(rng=generator(state.seed), price=0.0, demand=0, trading=0, largest=0,
                          clusters=0, largest_move=0.0)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(d["price"]), float(d["demand"]), float(d["trading"]), float(d["largest"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        rng = d["rng"]
        u, v = random_pairs(c["n"], c["p"], rng)
        sizes = cluster_sizes(c["n"], u, v)
        draw = rng.random(sizes.size)
        buys = draw < c["a"]
        sells = (draw >= c["a"]) & (draw < 2.0 * c["a"])
        demand = int(sizes[buys].sum() - sizes[sells].sum())
        change = demand / c["depth"]
        d.update(price=d["price"] + change, demand=demand,
                 trading=int(sizes[buys].sum() + sizes[sells].sum()), largest=int(sizes.max()),
                 clusters=int(sizes.size), largest_move=max(d["largest_move"], abs(change)))
        state.time = float(state.step + 1)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        return {"n_agents": c["n"], "n_periods": state.step, "price": float(d["price"]),
                "excess_demand": d["demand"], "price_change": d["demand"] / c["depth"],
                "n_trading": d["trading"], "n_clusters": d["clusters"],
                "largest_cluster": d["largest"], "largest_move": float(d["largest_move"])}
