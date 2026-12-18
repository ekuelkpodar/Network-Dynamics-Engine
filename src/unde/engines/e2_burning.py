"""Engine E2, graph burning (A. Bonato, J. Janssen, E. Roshanbin, 'How to
burn a graph', Internet Mathematics 12, 85-100 (2016)).

Executes :class:`~unde.spec.GraphBurningRule` on a static network (links
are taken both ways).  Every node is burned or unburned and stays burned.
Round t: every node burned in an earlier round burns its unburned
neighbours; then, if unburned nodes remain, one of them is chosen as the
source of fire x_t and burned.  The run ends when every node is burned; the
number of rounds is the length of the burning sequence (x_1, x_2, ...).

Strategies for the sources: ``random``; ``center-first`` (a node of least
eccentricity in the largest component first, then at random, so a
connected network burns within r + 1 rounds, Lemma 2.11); ``farthest``
(the unburned node farthest from the burned ones, ties at random); and
``sequence``, where the initial values give the round in which each node
is chosen (0: never).  In ``sequence`` a node the fire reaches in its own
round needs nothing more; one burned in an earlier round is skipped and the
sequence is marked invalid (d(x_i, x_j) < j - i).
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import GraphBurningRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState


def _bfs(adj: list[list[int]], sources: list[int]) -> NDArray[np.int64]:
    dist = np.full(len(adj), -1, np.int64)
    q = deque(sources)
    for s in sources:
        dist[s] = 0
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


class GraphBurningEngine(SteppedEngine):
    """Engine E2 for graph burning (see the module docstring)."""

    code = "E2"
    default_max_steps = 1_000_000
    substrate_kinds = ("static",)
    time_label = "Round"
    needs_max_time = False
    init_modes = ("random", "values")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, GraphBurningRule)

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, GraphBurningRule)
        n = graph.n_nodes
        if n < 1:
            raise ValueError(f"{spec.id}: the network needs at least one node")
        ptr, idx = np.asarray(graph.indptr, np.int64), np.asarray(graph.indices, np.int64)
        nb: list[set[int]] = [set() for _ in range(n)]
        for u in range(n):
            for v in idx[ptr[u]:ptr[u + 1]]:
                if int(v) != u:
                    nb[u].add(int(v))
                    nb[int(v)].add(u)
        return {"n": n, "adj": [sorted(s) for s in nb], "strategy": rule.strategy}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("burned nodes", "sources")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, d = state.compiled.data, state.data
        n = c["n"]
        order = np.zeros(n, np.int64)
        if c["strategy"] == "sequence":
            if init.mode != "values" or init.values is None or len(init.values) != n:
                raise ValueError("PM-499: the sequence strategy needs one initial value per node "
                                 "(the round in which it is chosen, 0 for none)")
            order = np.rint(np.asarray(init.values, np.float64)).astype(np.int64)
            rounds = order[order > 0]
            if len(np.unique(rounds)) != len(rounds):
                raise ValueError("PM-499: two nodes are chosen in the same round")
        d.update(rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 499]))),
                 burned=np.zeros(n, np.int64), source_round=np.zeros(n, np.int64), order=order,
                 front=[], sources=[], valid=True)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float((d["burned"] > 0).sum()), float(len(d["sources"]))]

    def _choose(self, state: SteppedState, t: int) -> int | None:
        c, d = state.compiled.data, state.data
        burned = d["burned"]
        free = np.flatnonzero(burned == 0)
        if c["strategy"] == "sequence":
            hit = np.flatnonzero(d["order"] == t)
            if not len(hit):
                return None
            x = int(hit[0])
            if burned[x]:
                if burned[x] < t:  # burned in an earlier round: not a burning sequence
                    d["valid"] = False
                return None
            return x
        if c["strategy"] == "center-first" and t == 1:
            # the largest component: label components by BFS
            label = np.full(c["n"], -1, np.int64)
            sizes: list[int] = []
            for s in range(c["n"]):
                if label[s] < 0:
                    reach = _bfs(c["adj"], [s]) >= 0
                    label[reach] = len(sizes)
                    sizes.append(int(reach.sum()))
            members = np.flatnonzero(label == int(np.argmax(sizes)))
            ecc = [int(_bfs(c["adj"], [int(v)]).max()) for v in members]
            best = members[np.asarray(ecc) == min(ecc)]
            return int(best[int(d["rng"].integers(len(best)))])
        if c["strategy"] == "farthest" and len(d["sources"]) > 0:
            dist = _bfs(c["adj"], [int(v) for v in np.flatnonzero(burned > 0)])
            dist[dist < 0] = c["n"] + 1  # unreachable from the fire: farthest of all
            far = free[dist[free] == dist[free].max()]
            return int(far[int(d["rng"].integers(len(far)))])
        return int(free[int(d["rng"].integers(len(free)))])

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        t = state.step + 1
        burned, adj = d["burned"], c["adj"]
        new: list[int] = []
        for u in d["front"]:
            for v in adj[u]:
                if burned[v] == 0:
                    burned[v] = t
                    new.append(v)
        if (burned > 0).all():
            d["front"] = new
            state.time = float(t)
            return "absorbed"
        x = self._choose(state, t)
        if x is not None:
            burned[x] = t
            d["source_round"][x] = t
            d["sources"].append(x)
            new.append(x)
        d["front"] = new
        state.time = float(t)
        if (burned > 0).all():
            return "absorbed"
        if not new and (c["strategy"] != "sequence" or not (d["order"] > t).any()):
            return "stalled"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        return {"rounds": int(state.step), "sources": len(d["sources"]),
                "all_burned": bool((d["burned"] > 0).all()), "valid_sequence": bool(d["valid"])}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"source": np.asarray(state.data["sources"], np.int64)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"burned_round": d["burned"].copy(), "source_round": d["source_round"].copy()}
