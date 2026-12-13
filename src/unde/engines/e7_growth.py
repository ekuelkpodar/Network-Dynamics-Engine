"""Engine E7, overload breakdown in a growing network.

Executes :class:`~unde.spec.GrowthOverloadRule`.  There is no input network:
the engine grows one, a link per time step, and after every link recomputes
the shortest-path load (betweenness) of every node; overloaded nodes lose all
their links, which changes the loads of the others, and so on until no node is
overloaded.  One step of the engine is one link added together with the
breakdowns it causes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import GrowthOverloadRule, ModelSpec
from .base import Compiled
from .rng import seed_state, uniform
from .stepped import SteppedEngine, SteppedState

#: a node breaks when load > limit * (1 + RTOL): the margin absorbs rounding in a
#: load that is mathematically equal to the limit
RTOL = 1e-9


@njit(cache=True, nogil=True)
def csr_of_links(n, eu, ev, count):  # type: ignore[no-untyped-def]
    """Adjacency (indptr, indices) of the undirected links (eu[e], ev[e]), e < count."""
    indptr = np.zeros(n + 1, np.int64)
    for e in range(count):
        indptr[eu[e] + 1] += 1
        indptr[ev[e] + 1] += 1
    for i in range(n):
        indptr[i + 1] += indptr[i]
    fill = indptr[:n].copy()
    indices = np.empty(2 * count, np.int64)
    for e in range(count):
        indices[fill[eu[e]]] = ev[e]
        fill[eu[e]] += 1
        indices[fill[ev[e]]] = eu[e]
        fill[ev[e]] += 1
    return indptr, indices


@njit(cache=True, nogil=True)
def load_and_distances(indptr, indices):  # type: ignore[no-untyped-def]
    """Shortest-path load of every node, the sum of 1/distance over all ordered
    pairs of connected nodes, and the size of the largest connected component.

    The load of v is the sum over ordered pairs (w, w') of nodes other than v of
    the share of the shortest paths from w to w' that pass through v (Brandes'
    algorithm; an unordered pair counts twice).
    """
    n = indptr.shape[0] - 1
    load = np.zeros(n, np.float64)
    dist = np.empty(n, np.int64)
    sigma = np.empty(n, np.float64)
    delta = np.empty(n, np.float64)
    order = np.empty(n, np.int64)
    inverse = 0.0
    largest = 1 if n > 0 else 0
    for s in range(n):
        if indptr[s + 1] == indptr[s]:
            continue
        dist[:] = -1
        dist[s] = 0
        sigma[s] = 1.0
        order[0] = s
        head, tail = 0, 1
        while head < tail:
            u = order[head]
            head += 1
            for j in range(indptr[u], indptr[u + 1]):
                v = indices[j]
                if dist[v] < 0:
                    dist[v] = dist[u] + 1
                    sigma[v] = 0.0
                    order[tail] = v
                    tail += 1
                if dist[v] == dist[u] + 1:
                    sigma[v] += sigma[u]
        if tail > largest:
            largest = tail
        for i in range(tail):
            delta[order[i]] = 0.0
        for i in range(tail - 1, 0, -1):
            w = order[i]
            inverse += 1.0 / dist[w]
            coeff = (1.0 + delta[w]) / sigma[w]
            for j in range(indptr[w], indptr[w + 1]):
                v = indices[j]
                if dist[v] == dist[w] - 1:
                    delta[v] += sigma[v] * coeff
            load[w] += delta[w]
    return load, inverse, largest


@njit(cache=True, nogil=True)
def attach(n, eu, ev, count, degree, new, preferential, rng):  # type: ignore[no-untyped-def]
    """Choose the node the new node ``new`` links to: any of the nodes 0..n-1
    other than ``new`` and its present neighbours, with probability proportional
    to degree + 1 (``preferential``) or uniformly.  Returns -1 if there is none."""
    blocked = np.zeros(n, np.bool_)
    blocked[new] = True
    for e in range(count):
        if eu[e] == new:
            blocked[ev[e]] = True
        elif ev[e] == new:
            blocked[eu[e]] = True
    total = 0.0
    for u in range(n):
        if not blocked[u]:
            total += degree[u] + 1.0 if preferential else 1.0
    if total == 0.0:
        return -1
    x = uniform(rng) * total
    last = -1
    for u in range(n):
        if blocked[u]:
            continue
        last = u
        x -= degree[u] + 1.0 if preferential else 1.0
        if x < 0.0:
            return u
    return last


@njit(cache=True, nogil=True)
def relax(n, eu, ev, count, degree, limit):  # type: ignore[no-untyped-def]
    """Remove the links of overloaded nodes until none is overloaded.

    Returns the number of links left, the number of nodes that broke, the number
    of rounds of removal, the final loads, the sum of inverse distances and the
    largest component.  ``eu``, ``ev`` and ``degree`` are updated in place.
    """
    broken, rounds = 0, 0
    while True:
        indptr, indices = csr_of_links(n, eu, ev, count)
        load, inverse, largest = load_and_distances(indptr, indices)
        over = load > limit * (1.0 + RTOL)
        if not over.any():
            return count, broken, rounds, load, inverse, largest
        rounds += 1
        broken += over.sum()
        kept = 0
        for e in range(count):
            if over[eu[e]] or over[ev[e]]:
                degree[eu[e]] -= 1
                degree[ev[e]] -= 1
            else:
                eu[kept] = eu[e]
                ev[kept] = ev[e]
                kept += 1
        count = kept


class GrowthOverloadEngine(SteppedEngine):
    """Engine E7 for :class:`~unde.spec.GrowthOverloadRule`."""

    code = "E7"
    default_max_steps = 1_000_000
    time_label = "Links added"
    substrate_kinds = ("none",)
    needs_max_time = True
    threaded = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, GrowthOverloadRule)
        m0, m = float(params[rule.initial_nodes]), float(params[rule.links_per_node])
        for name, value in ((rule.initial_nodes, m0), (rule.links_per_node, m)):
            if value != int(value) or value < 1:
                raise ValueError(f"{spec.id}: {name} must be a whole number, 1 or more")
        if m > m0:
            raise ValueError(f"{spec.id}: the first new node needs {int(m)} different nodes to link to, "
                             f"so {rule.initial_nodes} must be at least {rule.links_per_node}")
        if float(params[rule.max_load]) == 0.0 and float(params[rule.max_load_per_node]) == 0.0:
            raise ValueError(f"{spec.id}: with both load limits 0 every node that lies between two "
                             "others breaks at once; set one of them above 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return {"m0": int(float(params[rule.initial_nodes])), "m": int(float(params[rule.links_per_node])),
                "preferential": params[rule.attachment] == "preferential",
                "fixed": float(params[rule.max_load]), "per_node": float(params[rule.max_load_per_node])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("largest connected component", "links", "mean inverse distance",
                "nodes broken in this step")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        room = 4 * c["m0"] + 64
        state.data.update(
            n=c["m0"], count=0, t=0, eu=np.empty(room * c["m"], np.int64),
            ev=np.empty(room * c["m"], np.int64), degree=np.zeros(room, np.int64),
            rng=seed_state(np.uint64(state.seed)), load=np.zeros(c["m0"], np.float64),
            largest=1, inverse=0.0, broke=0, n_broken=0, n_break_steps=0, n_avalanches=0,
            largest_avalanche=0, first_break=float("nan"), last_break=float("nan"),
            largest_max=1, links_max=0, inverse_max=0.0, t_largest_max=0.0)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(d["largest"]), float(d["count"]), float(d["inverse"]), float(d["broke"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if d["t"] % c["m"] == 0:  # a new node arrives
            d["n"] += 1
            if d["n"] > d["degree"].size:
                d["degree"] = np.concatenate([d["degree"], np.zeros(d["degree"].size, np.int64)])
        n = d["n"]
        if d["count"] + 1 > d["eu"].size:
            d["eu"] = np.concatenate([d["eu"], np.empty(d["eu"].size, np.int64)])
            d["ev"] = np.concatenate([d["ev"], np.empty(d["ev"].size, np.int64)])
        eu, ev, degree = d["eu"], d["ev"], d["degree"]
        new = n - 1
        target = int(attach(n, eu, ev, d["count"], degree, new, c["preferential"], d["rng"]))
        if target >= 0:
            eu[d["count"]], ev[d["count"]] = new, target
            degree[new] += 1
            degree[target] += 1
            d["count"] += 1
        d["t"] += 1
        state.time = float(d["t"])
        # the number of nodes as the source counts it: initial nodes + time / links per node
        limit = c["fixed"] + c["per_node"] * (c["m0"] + d["t"] / c["m"])
        count, broken, rounds, load, inverse, largest = relax(n, eu, ev, d["count"], degree, limit)
        pairs = n * (n - 1)
        d.update(count=int(count), load=load, largest=int(largest), broke=int(broken),
                 inverse=float(inverse) / pairs if pairs else 0.0)
        if broken:
            if d["n_break_steps"] == 0:
                d["first_break"] = state.time
            d["last_break"] = state.time
            d["n_break_steps"] += 1
            d["n_broken"] += int(broken)
            d["n_avalanches"] += int(rounds > 1)
            d["largest_avalanche"] = max(d["largest_avalanche"], int(broken))
        if d["largest"] > d["largest_max"]:
            d.update(largest_max=d["largest"], t_largest_max=state.time)
        d["links_max"] = max(d["links_max"], d["count"])
        d["inverse_max"] = max(d["inverse_max"], d["inverse"])
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        between = ((d["last_break"] - d["first_break"]) / (d["n_break_steps"] - 1)
                   if d["n_break_steps"] > 1 else float("nan"))
        return {"n_nodes": int(d["n"]), "links_added": int(d["t"]), "links": int(d["count"]),
                "largest_component": int(d["largest"]), "mean_inverse_distance": float(d["inverse"]),
                "largest_component_max": int(d["largest_max"]),
                "time_of_largest_component_max": float(d["t_largest_max"]),
                "links_max": int(d["links_max"]), "mean_inverse_distance_max": float(d["inverse_max"]),
                "first_breakdown_time": float(d["first_break"]),
                "n_breakdown_steps": int(d["n_break_steps"]), "n_nodes_broken": int(d["n_broken"]),
                "n_avalanches": int(d["n_avalanches"]), "largest_breakdown": int(d["largest_avalanche"]),
                "mean_time_between_breakdowns": float(between)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"load": np.asarray(d["load"], np.float64).copy(),
                "degree": d["degree"][: d["n"]].copy()}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        rows = np.asarray(state.rows, np.float64).reshape(len(state.times), -1)
        t = np.asarray(state.times, np.float64)
        hit = rows[:, 3] > 0
        return {"breakdown_time": t[hit], "breakdown_size": rows[hit, 3].astype(np.int64)}
