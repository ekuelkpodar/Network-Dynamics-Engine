"""Engine E1, herding by information clusters (Eguíluz, Zimmermann 2000).

Executes :class:`~unde.spec.HerdingClusterRule`; there is no given network.
N agents start isolated and inactive.  At every iteration an agent j is
picked at random; with probability a it becomes active, buying or selling
with equal chance, and its whole cluster (the agents joined to it by links)
places the same order of size s (signed); then all links in the cluster are
removed.  Otherwise (probability 1 - a) a link is made between j and another
agent picked at random, which may merge two clusters.  The price moves as
P <- P exp(s / lambda).

One engine step runs the iterations up to and including the next order, so
the series has one row per order; the time is the number of iterations.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import HerdingClusterRule, ModelSpec
from .base import Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState


@njit(cache=True)
def until_order(cid, nxt, head, size, links, a, rng, counters):  # type: ignore[no-untyped-def]
    """Iterate until an order is placed; returns the signed order size.
    counters = [iterations, links in the network]."""
    n = cid.shape[0]
    while True:
        counters[0] += 1
        j = randint(rng, n)
        if uniform(rng) < a:
            c = cid[j]
            s = size[c]
            sign = 1 if uniform(rng) < 0.5 else -1
            counters[1] -= links[c]
            u = head[c]
            while u >= 0:
                v = nxt[u]
                cid[u] = u
                head[u] = u
                nxt[u] = -1
                size[u] = 1
                links[u] = 0
                u = v
            return sign * s
        k = randint(rng, n - 1)
        if k >= j:
            k += 1
        counters[1] += 1
        cj = cid[j]
        ck = cid[k]
        if cj == ck:
            links[cj] += 1
            continue
        if size[cj] < size[ck]:
            cj, ck = ck, cj
        # relabel ck's members into cj and append its list
        u = head[ck]
        last = u
        while u >= 0:
            cid[u] = cj
            last = u
            u = nxt[u]
        nxt[last] = head[cj]
        head[cj] = head[ck]
        size[cj] += size[ck]
        links[cj] += links[ck] + 1
        head[ck] = -1
        size[ck] = 0
        links[ck] = 0


class HerdingClusterEngine(SteppedEngine):
    """Engine E1 for herding by information clusters (see the module docstring)."""

    code = "E1"
    default_max_steps = 100_000
    time_label = "Iteration"
    substrate_kinds = ("none",)
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, HerdingClusterRule)
        n = float(params[rule.agents_param])
        if n != int(n) or n < 2:
            raise ValueError(f"{spec.id}: {rule.agents_param} must be a whole number, at least 2")
        if not 0.0 < float(params[rule.activation_param]) <= 1.0:
            raise ValueError(f"{spec.id}: {rule.activation_param} must be above 0 and at most 1")
        if not float(params[rule.liquidity_param]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.liquidity_param} must be positive")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, HerdingClusterRule)
        return {"n": int(float(params[rule.agents_param])), "a": float(params[rule.activation_param]),
                "lam": float(params[rule.liquidity_param])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("order size", "log price", "connectivity", "largest cluster")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.data["n"]
        ar = np.arange(n, dtype=np.int64)
        state.data.update(rng=seed_state(np.uint64(state.seed)), cid=ar.copy(), nxt=np.full(n, -1, np.int64),
                          head=ar.copy(), size=np.ones(n, np.int64), links=np.zeros(n, np.int64),
                          counters=np.zeros(2, np.int64), order=0, logp=0.0, orders=[], times=[])

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        n = state.compiled.data["n"]
        return [float(d["order"]), d["logp"], 2.0 * d["counters"][1] / n, float(d["size"].max())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        s = int(until_order(d["cid"], d["nxt"], d["head"], d["size"], d["links"], c["a"], d["rng"],
                            d["counters"]))
        d["order"] = s
        d["logp"] += s / c["lam"]
        d["orders"].append(s)
        d["times"].append(int(d["counters"][0]))
        state.time = float(d["counters"][0])
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        n = state.compiled.data["n"]
        sizes = np.abs(np.asarray(d["orders"], np.int64))
        return {"orders": int(sizes.size), "iterations": int(d["counters"][0]),
                "mean_order_size": float(sizes.mean()) if sizes.size else 0.0,
                "largest_order": int(sizes.max()) if sizes.size else 0,
                "connectivity": 2.0 * float(d["counters"][1]) / n, "log_price": float(d["logp"])}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"time": np.asarray(d["times"], np.int64), "order": np.asarray(d["orders"], np.int64)}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return 1
