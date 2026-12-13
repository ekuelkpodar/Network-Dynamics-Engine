"""Engine E10, cluster growth: percolation processes that grow from chosen nodes.

Two kinds of rule share the engine code E10 with the removal processes of
:mod:`unde.engines.e10_structural`; :func:`unde.engines.engine_for` picks the
implementation from the kind of rule.

* :class:`~unde.spec.DirectedPercolationRule` on a directed graph: every arc
  (or node) is open with a fixed probability and the cluster is what can be
  reached from the initial nodes along open arcs, following their direction.
  One step reaches the nodes one arc further away, so on a layered graph a
  step is a time step of the equivalent dynamic process.
* :class:`~unde.spec.InvasionRule` on an undirected graph: every node (or
  edge) carries a random number and the cluster takes, one move per step, the
  element with the smallest number on its boundary.

In both, the state of an element is drawn once and never again (a quenched
medium).  Directed percolation draws it when the element is first examined,
which gives the same distribution as drawing everything in advance because no
element is drawn twice.
"""

from __future__ import annotations

import heapq
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import DirectedPercolationRule, InvasionRule, ModelSpec
from . import structural as sk
from .base import Compiled
from .rng import seed_state, uniform
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator


@njit(cache=True, nogil=True)
def _directed_step(indptr, indices, site, p, random, codes, opened, reached_at,  # type: ignore[no-untyped-def]
                   frontier, n_active, new, time):
    """Follow the arcs out of the active nodes ``frontier[:n_active]``.

    Draws the state of every arc (or, with ``site``, of every target node not
    examined before), writes the nodes reached for the first time to ``new``
    and returns how many there are.
    """
    m = 0
    for i in range(n_active):
        u = frontier[i]
        codes[u] = 1
        for j in range(indptr[u], indptr[u + 1]):
            v = indices[j]
            if site:
                if opened[v] < 0:
                    opened[v] = 1 if uniform(random) < p else 0
                is_open = opened[v] == 1
            else:
                opened[j] = 1 if uniform(random) < p else 0
                is_open = opened[j] == 1
            if is_open and codes[v] == 0:
                codes[v] = 2
                reached_at[v] = time
                new[m] = v
                m += 1
    return m


class DirectedPercolationEngine(SteppedEngine):
    """Engine E10 for :class:`~unde.spec.DirectedPercolationRule`."""

    code = "E10"
    default_max_steps = 1_000_000
    time_label = "Time step"
    allow_directed = True
    needs_directed = True
    init_modes = ("random", "nodes")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, DirectedPercolationRule)
        if graph.kind != "static" or not graph.directed:
            raise ValueError(f"{spec.id} needs a directed graph: the arrows give the preferred direction")
        return {"p": float(params[rule.occupation]), "site": rule.element == "site",
                "indptr": graph.indptr, "indices": graph.indices.astype(np.int64)}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("dry", "wet", "active")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return self.states(compiled)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.graph.n_nodes
        seeds = choose_nodes(init, n, generator(state.seed))
        state.codes = np.zeros(n, np.int8)
        state.codes[seeds] = 2
        # -1: not examined yet; 0: closed; 1: open.  Indexed by arc (bond) or node (site).
        size = n if state.compiled.data["site"] else state.compiled.data["indices"].size
        reached_at = np.full(n, -1, np.int64)
        reached_at[seeds] = 0
        frontier = np.empty(n, np.int64)
        frontier[:seeds.size] = seeds
        state.data.update(random=seed_state(np.uint64(state.seed)), frontier=frontier,
                          spare=np.empty(n, np.int64), n_active=int(seeds.size),
                          n_wet=int(seeds.size), duration=0, opened=np.full(size, -1, np.int8),
                          reached_at=reached_at)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        n = state.compiled.graph.n_nodes
        return [float(n - d["n_wet"]), float(d["n_wet"] - d["n_active"]), float(d["n_active"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        state.time = float(state.step + 1)
        new = _directed_step(c["indptr"], c["indices"], c["site"], c["p"], d["random"], state.codes,
                             d["opened"], d["reached_at"], d["frontier"], d["n_active"], d["spare"],
                             state.step + 1)
        d["frontier"], d["spare"] = d["spare"], d["frontier"]
        d["n_active"] = new
        d["n_wet"] += new
        if not new:
            return "absorbed"
        d["duration"] += 1
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        n = state.compiled.graph.n_nodes
        return {"n_nodes": n, "cluster_size": d["n_wet"], "cluster_fraction": d["n_wet"] / n,
                "duration": d["duration"], "n_active": d["n_active"]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "reached_at": state.data["reached_at"].copy()}


class InvasionEngine(SteppedEngine):
    """Engine E10 for :class:`~unde.spec.InvasionRule`.  One step is one move of the invader."""

    code = "E10"
    default_max_steps = 10_000_000
    time_label = "Step"
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, InvasionRule)
        sink = np.asarray(params[rule.sink], dtype=float)
        if np.any(sink != np.floor(sink)) or np.unique(sink).size != sink.size:
            raise ValueError(f"{spec.id}: the sink must be a list of distinct node numbers")
        if rule.element == "bond" and params[rule.trapping] == "on":
            raise ValueError(f"{spec.id}: trapping is implemented for the site version only")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        n = graph.n_nodes
        sink = np.asarray(params[rule.sink], dtype=np.int64).ravel()
        if sink.max() >= n:
            raise ValueError(f"{spec.id}: sink node outside the graph")
        exits = np.zeros(n, np.bool_)
        exits[sink] = True
        indptr, indices = graph.indptr, graph.indices.astype(np.int64)
        data: dict[str, Any] = {"indptr": indptr, "indices": indices, "exits": exits,
                                "bond": rule.element == "bond",
                                "trapping": params[rule.trapping] == "on",
                                "to_end": params[rule.stop_at] == "end"}
        if data["bond"]:
            data["rev"] = sk.reverse_edge_index(indptr, indices)
            rows = np.repeat(np.arange(n), np.diff(indptr))
            data["upper"] = np.flatnonzero(rows < indices)
        return data

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("defender", "invader", "trapped defender")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return self.states(compiled)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, d = state.compiled.data, state.data
        n = state.compiled.graph.n_nodes
        indptr, indices = c["indptr"], c["indices"]
        rng = generator(state.seed)
        seeds = choose_nodes(init, n, rng)
        if c["exits"][seeds].any():
            raise ValueError(f"{state.compiled.spec.id}: an initial node cannot also be a sink node")
        if c["bond"]:
            # one number per undirected edge, stored on both of its directions
            r = np.empty(indices.size, np.float64)
            r[c["upper"]] = rng.random(c["upper"].size)
            r[c["rev"][c["upper"]]] = r[c["upper"]]
        else:
            r = rng.random(n)
        codes = np.zeros(n, np.int8)
        codes[seeds] = 1
        order = np.full(n, -1, np.int64)
        order[seeds] = 0
        state.codes = codes
        d.update(r=r, order=order, heap=[], queued=np.zeros(n, np.bool_),
                 counts=[n - int(seeds.size), int(seeds.size), 0], moves=0, largest=0.0,
                 breakthrough=0, exits=c["exits"].copy(), defender=codes == 0,
                 owner=np.zeros(n, np.int64), base=1, link=np.empty(n, np.int64),
                 chain=np.empty(n, np.int64), out=np.empty(n, np.int64),
                 via=np.full(n, -1, np.int64))  # bond version: the stored edge a node was taken through
        if c["trapping"]:
            # defender nodes that have no way to the sink from the start
            label, sizes = sk.components(indptr, indices, d["defender"], np.zeros(n, np.int64))
            free = np.zeros(sizes.size, np.bool_)
            free[label[d["exits"]]] = True
            self._trap(state, np.flatnonzero(d["defender"] & ~free[label]))
        for u in seeds:
            self._expose(state, int(u))

    def _trap(self, state: SteppedState, nodes: NDArray[np.int64]) -> None:
        d = state.data
        assert state.codes is not None
        state.codes[nodes] = 2
        d["defender"][nodes] = False
        d["counts"][0] -= int(nodes.size)
        d["counts"][2] += int(nodes.size)

    def _expose(self, state: SteppedState, u: int) -> None:
        """Put what the newly invaded node ``u`` brings to the boundary on the heap."""
        c, d = state.compiled.data, state.data
        indices, defender, heap, r = c["indices"], d["defender"], d["heap"], d["r"]
        for j in range(int(c["indptr"][u]), int(c["indptr"][u + 1])):
            v = int(indices[j])
            if not defender[v]:
                continue
            if c["bond"]:
                heapq.heappush(heap, (float(r[j]), j, v))
            elif not d["queued"][v]:
                d["queued"][v] = True
                heapq.heappush(heap, (float(r[v]), v, v))

    def _row(self, state: SteppedState) -> list[float]:
        return [float(x) for x in state.data["counts"]]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        codes = state.codes
        assert codes is not None
        heap, defender = d["heap"], d["defender"]
        while heap:
            value, via, x = heapq.heappop(heap)
            if defender[x]:
                break
        else:
            return "absorbed"
        d["moves"] += 1
        state.time = float(d["moves"])
        codes[x] = 1
        defender[x] = False
        d["order"][x] = d["moves"]
        d["via"][x] = via
        d["counts"][0] -= 1
        d["counts"][1] += 1
        d["largest"] = max(d["largest"], value)
        was_exit = bool(d["exits"][x])
        if was_exit:
            d["exits"][x] = False
            if not d["breakthrough"]:
                d["breakthrough"] = d["moves"]
            if not c["to_end"]:
                return "absorbed"
        if c["trapping"]:
            indptr, indices = c["indptr"], c["indices"]
            near = indices[indptr[x]:indptr[x + 1]]
            near = near[defender[near]]
            # x itself had a way out, so a single defender neighbour keeps one unless x was the exit
            if near.size > 1 or was_exit:
                count = sk.cut_off_regions(indptr, indices, defender, d["exits"], near, not was_exit,
                                           d["owner"], d["base"], d["link"], d["chain"], d["out"])
                d["base"] += int(near.size)
                if count:
                    self._trap(state, d["out"][:count].copy())
        self._expose(state, x)
        return None

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return max(1, int(state.compiled.graph.n_nodes) // max(1, n_frames))

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        n = state.compiled.graph.n_nodes
        return {"n_nodes": n, "n_invaded": d["counts"][1], "invaded_fraction": d["counts"][1] / n,
                "n_trapped": d["counts"][2], "n_moves": d["moves"],
                "largest_accepted": float(d["largest"]), "breakthrough_move": d["breakthrough"]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        out: dict[str, NDArray[Any]] = {"final_state": state.codes.copy(),
                                        "invasion_order": state.data["order"].copy()}
        if not state.compiled.data["bond"]:
            out["random_number"] = state.data["r"].copy()
        return out
