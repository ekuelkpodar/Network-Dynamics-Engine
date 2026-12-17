"""Engine E1, target-centred gossip (Lind, da Silva, Andrade, Herrmann 2007).

Executes :class:`~unde.spec.TargetGossipRule` on an undirected, unweighted
:class:`~unde.substrates.static.StaticGraph`.  The gossip is about one node,
the victim, and spreads only among the victim's neighbourhood (nodes 1, or 1
and 2, links away; the victim itself excluded), along links between those
nodes.  An originator, a neighbour of the victim, knows it at t = 0.

At every step each spreading node, with probability q, tells all its
neighbours in the neighbourhood that do not know yet; nodes told at a step
spread from the next step on.  ``repeated``: every node that knows is a
spreader at every step; ``once``: only the nodes told at the previous step
are.  The run ends (``absorbed``) when no spreader has a neighbour left to
tell (``repeated``), or no node told at the last step has one (``once``);
with q = 0 it ends after the first step.

Reported as the source defines them: the spread factor f = n_f / k (n_f
nodes that know at the end, k the size of the neighbourhood, the victim's
degree for reach 1) and the spreading time tau, the step at which the last
of them heard it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, TargetGossipRule
from .base import Compiled, check_nodes
from .stepped import SteppedEngine, SteppedState, generator


def neighbourhood(indptr: NDArray[np.int64], indices: NDArray[np.int64], victim: int,
                  reach: int) -> NDArray[np.bool_]:
    """Nodes 1 .. ``reach`` links from ``victim`` (the victim excluded)."""
    n = indptr.size - 1
    dist = np.full(n, -1, np.int64)
    dist[victim] = 0
    frontier = [victim]
    for d in range(1, reach + 1):
        nxt = []
        for u in frontier:
            for v in indices[indptr[u]:indptr[u + 1]]:
                if dist[v] < 0:
                    dist[v] = d
                    nxt.append(int(v))
        frontier = nxt
    return dist > 0


class TargetGossipEngine(SteppedEngine):
    """Engine E1 for target-centred gossip (see the module docstring)."""

    code = "E1"
    default_max_steps = 100_000
    time_label = "Step"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, TargetGossipRule)
        if not 0.0 <= float(params[rule.spread_param]) <= 1.0:
            raise ValueError(f"{spec.id}: {rule.spread_param} must be a probability")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, TargetGossipRule)
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights")
        indptr = np.asarray(graph.indptr, np.int64)
        indices = np.asarray(graph.indices, np.int64)
        if not np.any(np.diff(indptr) > 0):
            raise ValueError(f"{spec.id}: the network has no links, so no node has a neighbour to "
                             "start the gossip")
        return {"indptr": indptr, "indices": indices, "q": float(params[rule.spread_param]),
                "reach": int(rule.reach), "once": rule.attempts == "once"}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("informed", "informed share")

    def _pick(self, init: InitSpec, indptr: NDArray[np.int64], indices: NDArray[np.int64],
              rng: np.random.Generator) -> tuple[int, int]:
        n = indptr.size - 1
        deg = np.diff(indptr)
        if init.mode == "nodes":
            nodes = check_nodes(init.nodes, n)
            if nodes.size > 2:
                raise ValueError("give the victim and, optionally, the originator: at most two nodes")
            victim = int(nodes[0])
            if deg[victim] == 0:
                raise ValueError(f"node {victim} has no neighbours, so nobody can start gossip about it")
        elif init.mode == "random":
            if init.count != 1:
                raise ValueError("the gossip is about one node: choose one victim")
            nodes = np.empty(0, np.int64)
            victim = int(rng.choice(np.flatnonzero(deg > 0)))
        else:
            raise ValueError(f"init mode {init.mode!r} is not available for this model")
        nb = indices[indptr[victim]:indptr[victim + 1]]
        if nodes.size == 2:
            origin = int(nodes[1])
            if origin not in nb:
                raise ValueError(f"the originator (node {origin}) must be a neighbour of the victim "
                                 f"(node {victim})")
        else:
            origin = int(nb[rng.integers(nb.size)])
        return victim, origin

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        victim, origin = self._pick(init, c["indptr"], c["indices"], rng)
        inside = neighbourhood(c["indptr"], c["indices"], victim, c["reach"])
        told = np.full(inside.size, -1, np.int64)
        told[origin] = 0
        state.data.update(rng=rng, victim=victim, origin=origin, inside=inside, told=told,
                          size=int(inside.sum()), informed=1, tau=0)

    def _open(self, nodes: NDArray[np.int64], d: dict[str, Any], c: dict[str, Any]) -> bool:
        """Whether any of ``nodes`` has a neighbour in the neighbourhood left to tell."""
        indptr, indices = c["indptr"], c["indices"]
        for u in nodes:
            nb = indices[indptr[u]:indptr[u + 1]]
            if np.any(d["inside"][nb] & (d["told"][nb] < 0)):
                return True
        return False

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        t = state.step + 1
        told, inside = d["told"], d["inside"]
        if c["once"]:
            spreaders = np.flatnonzero(told == t - 1)
        else:
            spreaders = np.flatnonzero(told >= 0)
        indptr, indices, rng = c["indptr"], c["indices"], d["rng"]
        new = 0
        for u in spreaders:
            if rng.random() >= c["q"]:
                continue
            nb = indices[indptr[u]:indptr[u + 1]]
            fresh = nb[inside[nb] & (told[nb] < 0)]
            told[fresh] = t
            new += int(fresh.size)
        if new:
            d["informed"] += new
            d["tau"] = t
        state.time = float(t)
        if c["q"] == 0.0:
            return "absorbed"
        live = np.flatnonzero(told == t) if c["once"] else np.flatnonzero(told >= 0)
        return None if self._open(live, d, c) else "absorbed"

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(d["informed"]), d["informed"] / d["size"]]

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        c = state.compiled.data
        return {"victim": int(d["victim"]), "originator": int(d["origin"]),
                "degree": int(c["indptr"][d["victim"] + 1] - c["indptr"][d["victim"]]),
                "neighbourhood_size": int(d["size"]), "informed": int(d["informed"]),
                "spread_factor": d["informed"] / d["size"], "spreading_time": int(d["tau"]),
                "steps": int(state.step)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"time_told": d["told"].copy(), "in_neighbourhood": d["inside"].astype(np.int8)}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return 1
