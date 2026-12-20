"""Engine E10, shortest-path percolation (Kim and Radicchi, Phys. Rev.
Lett. 133 (2024) 047402).

Executes :class:`~unde.spec.ShortestPathPercolationRule`.  The graph is
an Erdos-Renyi graph with exactly k N / 2 edges.  Agents arrive one at a
time with a uniformly random origin-destination pair; a breadth-first
search from the origin, cut off at depth C, finds the destination's
distance and the number of shortest paths to every node on the way, and
one shortest path is drawn uniformly at random by walking back from the
destination to a predecessor with probability proportional to its
number of shortest paths.  Its edges are removed.  Agents whose demand
cannot be supplied (no path, or a path longer than C) change nothing;
they are counted in ``t`` but take no step.

After every supplied demand the clusters are recomputed, so the run
records the percolation strength P (largest cluster over N) and the
average size S of the other clusters (sum of s^2 over N, largest
excluded) against the fraction p of removed edges.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, ShortestPathPercolationRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("nodes", "mean_degree", "budget", "max_removed", "patience")


@njit(cache=True)
def _supply(  # type: ignore[no-untyped-def]
        indptr, indices, edge_of, alive, budget, origins, destinations, dist, count, queue):
    """Try the demands in order until one is supplied.  Returns (demands tried, number
    of edges removed); the removed edges are cleared in ``alive``."""
    n = indptr.size - 1
    for t in range(origins.size):
        o, dst = origins[t], destinations[t]
        if o == dst:
            continue
        # breadth-first search from o, cut at depth ``budget``, stopping at dst's level
        head, tail = 0, 1
        queue[0] = o
        dist[o] = 0
        count[o] = 1.0
        found = False
        while head < tail:
            v = queue[head]
            head += 1
            if dist[v] >= budget:
                continue
            if found and dist[v] >= dist[dst]:
                continue
            for h in range(indptr[v], indptr[v + 1]):
                if not alive[edge_of[h]]:
                    continue
                w = indices[h]
                if dist[w] < 0:
                    dist[w] = dist[v] + 1
                    count[w] = count[v]
                    queue[tail] = w
                    tail += 1
                    if w == dst:
                        found = True
                elif dist[w] == dist[v] + 1:
                    count[w] += count[v]
        removed = 0
        if found:
            # walk back from dst, choosing each predecessor with probability
            # proportional to its number of shortest paths from o
            v = dst
            while v != o:
                total = 0.0
                for h in range(indptr[v], indptr[v + 1]):
                    w = indices[h]
                    if alive[edge_of[h]] and dist[w] == dist[v] - 1 and dist[w] >= 0:
                        total += count[w]
                r = np.random.random() * total  # noqa: NPY002  (numba's generator)
                pick = -1
                for h in range(indptr[v], indptr[v + 1]):
                    w = indices[h]
                    if alive[edge_of[h]] and dist[w] == dist[v] - 1 and dist[w] >= 0:
                        r -= count[w]
                        pick = h
                        if r <= 0.0:
                            break
                alive[edge_of[pick]] = False
                removed += 1
                v = indices[pick]
        for i in range(tail):
            dist[queue[i]] = -1
            count[queue[i]] = 0.0
        if found:
            return t + 1, removed
    _ = n
    return origins.size, 0


@njit(cache=True)
def _seed(value):  # type: ignore[no-untyped-def]
    """Seed the generator the compiled kernels draw path choices from."""
    np.random.seed(value)  # noqa: NPY002  (seeds numba's own generator)


@njit(cache=True)
def _clusters(n, eu, ev, alive):  # type: ignore[no-untyped-def]
    """Largest cluster and sum of squared sizes of the others."""
    parent = np.arange(n)
    for e in range(eu.size):
        if not alive[e]:
            continue
        a, b = eu[e], ev[e]
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        if a != b:
            parent[max(a, b)] = min(a, b)
    size = np.zeros(n, np.int64)
    for x in range(n):
        r = x
        while parent[r] != r:
            r = parent[r]
        size[r] += 1
    big = 0
    sq = 0.0
    for x in range(n):
        sq += size[x] * size[x]
        big = max(big, size[x])
    return big, sq - big * big


class ShortestPathPercolationEngine(SteppedEngine):
    """Engine E10 for shortest-path percolation (see the module docstring)."""

    code = "E10"
    default_max_steps = 10_000_000
    time_label = "Fraction of edges removed"
    substrate_kinds = ("none",)
    threaded = True

    def _values(self, params: dict[str, Any], rule: ShortestPathPercolationRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ShortestPathPercolationRule)
        v = self._values(params, rule)
        if v["nodes"] != int(v["nodes"]) or v["nodes"] < 2:
            raise ValueError(f"{spec.id}: the number of nodes must be a whole number of at "
                             "least two")
        if v["mean_degree"] * v["nodes"] / 2.0 > v["nodes"] * (v["nodes"] - 1) / 2.0:
            raise ValueError(f"{spec.id}: more edges than pairs of nodes")
        if v["budget"] < 1:
            raise ValueError(f"{spec.id}: the budget C must be at least one")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        v = self._values(params, rule)
        n = int(v["nodes"])
        return {**v, "n": n, "c": int(min(v["budget"], n)),
                "m": round(v["mean_degree"] * n / 2.0)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("percolation strength", "average cluster size", "demands")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        n, m = c["n"], c["m"]
        total = n * (n - 1) // 2
        k = np.sort(rng.choice(total, size=m, replace=False)).astype(np.int64)
        i = ((1.0 + np.sqrt(1.0 + 8.0 * k.astype(np.float64))) / 2.0).astype(np.int64)
        i -= i * (i - 1) // 2 > k
        i += i * (i + 1) // 2 <= k
        j = k - i * (i - 1) // 2
        heads = np.concatenate((i, j))
        tails = np.concatenate((j, i))
        edge = np.concatenate((np.arange(m), np.arange(m)))
        order = np.argsort(heads, kind="stable")
        indptr = np.concatenate(([0], np.cumsum(np.bincount(heads, minlength=n)))).astype(np.int64)
        big, sq = _clusters(n, i, j, np.ones(m, np.bool_))
        _seed(int(rng.integers(2**31)))
        state.data.update(rng=rng, eu=i, ev=j, indptr=indptr, indices=tails[order],
                          edge_of=edge[order], alive=np.ones(m, np.bool_), removed=0,
                          demands=0, dist=np.full(n, -1, np.int64), count=np.zeros(n),
                          queue=np.zeros(n, np.int64), big=int(big), sq=float(sq),
                          best=(0.0, -1.0, 0), jump=(0.0, 0.0), done=False)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        return [d["big"] / c["n"], d["sq"] / c["n"], float(d["demands"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        n = c["n"]
        limit = c["patience"] * n * n
        idle = 0
        while True:
            batch = 4096
            o = d["rng"].integers(0, n, size=batch)
            t = d["rng"].integers(0, n, size=batch)
            used, removed = _supply(d["indptr"], d["indices"], d["edge_of"], d["alive"], c["c"],
                                    o, t, d["dist"], d["count"], d["queue"])
            d["demands"] += int(used)
            if removed:
                break
            idle += int(used)
            if idle >= limit:
                return "absorbed"
        before = d["big"]
        d["removed"] += int(removed)
        big, sq = _clusters(n, d["eu"], d["ev"], d["alive"])
        d.update(big=int(big), sq=float(sq))
        p = d["removed"] / c["m"]
        state.time = p
        if sq / n > d["best"][1]:
            d["best"] = (p, sq / n, d["demands"])
        if (before - big) / n > d["jump"][1]:
            d["jump"] = (p, (before - big) / n)
        return "absorbed" if p >= c["max_removed"] or d["removed"] >= c["m"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        return {"n_nodes": c["n"], "n_edges": c["m"], "budget": c["c"],
                "removed_fraction": d["removed"] / c["m"],
                "percolation_strength": d["big"] / c["n"], "demands": d["demands"],
                "pseudocritical_p": float(d["best"][0]), "peak_cluster_size": float(d["best"][1]),
                "pseudocritical_demands": int(d["best"][2]),
                "largest_jump_p": float(d["jump"][0]), "largest_jump": float(d["jump"][1]),
                "ordinary_threshold": 1.0 - 1.0 / c["mean_degree"]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        n = state.compiled.data["n"]
        deg = np.bincount(d["eu"][d["alive"]], minlength=n) + np.bincount(d["ev"][d["alive"]],
                                                                         minlength=n)
        return {"remaining_degree": deg.astype(np.float64)}
