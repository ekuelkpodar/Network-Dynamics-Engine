"""Engine E1, reinforced random walk: a walker that makes the links it uses
more likely to be used again.

Executes :class:`~unde.spec.ReinforcedWalkRule` specs on an undirected
:class:`~unde.substrates.static.StaticGraph` (the edge-reinforced random walk
of Coppersmith and Diaconis, as defined in Pemantle 2007, Sec. 5).  One engine
step is one step of the walk.

Every link e has a weight W(e), 1 at the start (the link's weight, if the
network has weights).  A walker on node v moves to the neighbour w with
probability

    W({v, w}) / sum of W({v, z}) over the neighbours z of v,

and the weight of the link it crossed is then raised by the increment:

* scheme ``every``: at every crossing, in either direction (the source's
  definition has the increment 1; Sec. 5.1 generalises it to a constant c);
* scheme ``once``: only the first time the link is crossed (the
  once-reinforced walk of the source's Sec. 5.2, weights 1 and 1 + delta).

The walk has no end; a run stops at the step limit.  A single run and an
ensemble use the same compiled kernel, :func:`reinforced_steps`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, ReinforcedWalkRule
from .base import BatchOutput, Compiled, check_nodes
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState
from .structural import reverse_edge_index

UNVISITED, VISITED, WALKER = 0, 1, 2
#: most steps one run makes (an engineering limit, not from the source: a single
#: run keeps a row of its series for every step).  A run that gets this far ends
#: with the reason "size-limit".
MOST_STEPS = 2_000_000


@njit(cache=True)
def reinforced_steps(position, n_steps, indptr, indices, rev, weight, crossings, visits, increment, once, rng):  # type: ignore[no-untyped-def]
    """Take ``n_steps`` steps from ``position``; returns the new position.

    ``weight[j]`` is the weight of the link stored at position j of the
    adjacency (both stored directions of a link hold the same value),
    ``crossings[j]`` the number of times it was crossed in that direction and
    ``visits[v]`` the number of arrivals at node v; all three are updated.
    """
    u = position
    for _ in range(n_steps):
        lo = indptr[u]
        hi = indptr[u + 1]
        total = 0.0
        for j in range(lo, hi):
            total += weight[j]
        x = uniform(rng) * total
        arc = hi - 1
        acc = 0.0
        for j in range(lo, hi):
            acc += weight[j]
            if x < acc:
                arc = j
                break
        back = rev[arc]
        if not once or crossings[arc] + crossings[back] == 0:
            weight[arc] += increment
            weight[back] = weight[arc]
        crossings[arc] += 1
        u = indices[arc]
        visits[u] += 1
    return u


@njit(cache=True)
def _summary(start, u, crossings, rev, visits):  # type: ignore[no-untyped-def]
    """Visited nodes, returns to the start, links crossed and the largest
    number of crossings of one link."""
    seen = 0
    for v in range(visits.shape[0]):
        if visits[v] > 0 or v == start:
            seen += 1
    used = 0
    most = 0
    for j in range(crossings.shape[0]):
        if j <= rev[j]:
            both = crossings[j] + crossings[rev[j]]
            if both > 0:
                used += 1
            if both > most:
                most = both
    return seen, visits[start], used, most


@njit(cache=True, parallel=True)
def _batch(seeds, n, start_fixed, limit, indptr, indices, rev, weight0, increment, once):  # type: ignore[no-untyped-def]
    n_real = seeds.shape[0]
    out = np.zeros((n_real, 6), np.int64)
    for r in prange(n_real):
        rng = seed_state(seeds[r])
        start = start_fixed if start_fixed >= 0 else randint(rng, n)
        weight = weight0.copy()
        crossings = np.zeros(indices.shape[0], np.int64)
        visits = np.zeros(n, np.int64)
        u = reinforced_steps(start, limit, indptr, indices, rev, weight, crossings, visits, increment, once, rng)
        seen, back, used, most = _summary(start, u, crossings, rev, visits)
        out[r, 0], out[r, 1], out[r, 2], out[r, 3], out[r, 4], out[r, 5] = start, u, seen, back, used, most
    return out


def _start(init: InitSpec, n: int) -> int:
    """The start node an :class:`InitSpec` names, or -1 for a random one."""
    if init.mode == "nodes":
        nodes = check_nodes(init.nodes, n)
        if nodes.size != 1:
            raise ValueError("a walk starts from exactly one node")
        return int(nodes[0])
    if init.mode == "random":
        if init.count != 1:
            raise ValueError("a walk starts from exactly one node")
        return -1
    raise ValueError(f"init mode {init.mode!r} is not available for this model")


class ReinforcedWalkEngine(SteppedEngine):
    """Engine E1 for reinforced random walks (see the module docstring)."""

    code = "E1"
    default_max_steps = 10_000
    time_label = "Step"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")
    single_start = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ReinforcedWalkRule)
        c = float(params[rule.increment])
        if not (np.isfinite(c) and c >= 0.0):
            raise ValueError(f"{spec.id}: {rule.increment} must be a number that is not negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ReinforcedWalkRule)
        if graph.n_nodes < 2:
            raise ValueError(f"{spec.id}: the network needs at least two nodes")
        if int(graph.out_degree.min()) < 1:
            raise ValueError(f"{spec.id}: every node needs at least one link")
        if graph.weights is None:
            weight0 = np.ones(graph.indices.size, np.float64)
        else:
            weight0 = np.asarray(graph.weights, np.float64).copy()
            if not (np.all(np.isfinite(weight0)) and np.all(weight0 > 0)):
                raise ValueError(f"{spec.id}: link weights are the weights at the start and must be "
                                 "greater than 0")
        indptr = np.asarray(graph.indptr, np.int64)
        indices = np.asarray(graph.indices, np.int64)
        return {"indptr": indptr, "indices": indices, "rev": reverse_edge_index(indptr, indices),
                "weight0": weight0, "increment": float(params[rule.increment]),
                "once": rule.scheme == "once"}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, ReinforcedWalkRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*self.states(compiled), "position", "links crossed", "largest share of crossings on one link")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = int(state.compiled.graph.n_nodes)
        rng = seed_state(np.uint64(state.seed))
        start = _start(init, n)
        if start < 0:
            start = int(randint(rng, n))
        when = np.full(n, np.nan)
        when[start] = 0.0
        state.codes = np.zeros(n, np.int8)
        state.codes[start] = WALKER
        state.data.update(rng=rng, start=start, position=start, weight=c["weight0"].copy(),
                          crossings=np.zeros(c["indices"].size, np.int64), visits=np.zeros(n, np.int64),
                          when=when, seen=1, used=0, most=0)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        assert state.codes is not None
        share = d["most"] / state.step if state.step else 0.0
        return [float(state.codes.size - d["seen"]), float(d["seen"] - 1), 1.0, float(d["position"]),
                float(d["used"]), float(share)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        old = d["position"]
        u = int(reinforced_steps(old, 1, c["indptr"], c["indices"], c["rev"], d["weight"], d["crossings"],
                                 d["visits"], c["increment"], c["once"], d["rng"]))
        # the link just crossed: the stored direction old -> u and its reverse
        lo, hi = int(c["indptr"][old]), int(c["indptr"][old + 1])
        arc = lo + int(np.searchsorted(c["indices"][lo:hi], u))
        both = int(d["crossings"][arc] + d["crossings"][c["rev"][arc]])
        if both == 1:
            d["used"] += 1
        d["most"] = max(d["most"], both)
        state.time = float(state.step + 1)
        state.codes[old] = VISITED
        if d["visits"][u] == 1 and u != d["start"]:
            d["seen"] += 1
            d["when"][u] = state.time
        state.codes[u] = WALKER
        d["position"] = u
        return None

    def advance(self, state: SteppedState, stop: StopSpec) -> str:
        """As the base class, with the engine's own ceiling of :data:`MOST_STEPS`."""
        limit = self.default_max_steps if stop.max_steps is None else int(stop.max_steps)
        why = super().advance(state, stop.model_copy(update={"max_steps": min(limit, MOST_STEPS)}))
        if why == "step-limit" and state.step >= MOST_STEPS:
            state.stop_reason = why = "size-limit"
        return why

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        assert state.codes is not None
        return {"n_nodes": int(state.codes.size), "steps": int(state.step),
                "start_node": int(d["start"]), "final_node": int(d["position"]),
                "visited_nodes": int(d["seen"]), "returns_to_start": int(d["visits"][d["start"]]),
                "links_crossed": int(d["used"]), "most_crossings_of_a_link": int(d["most"]),
                "largest_crossing_share": d["most"] / state.step if state.step else float("nan")}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        assert state.codes is not None
        visits = d["visits"].copy()
        visits[d["start"]] += 1  # the start counts as a visit
        return {"final_state": state.codes.copy(), "visit_step": d["when"].copy(), "visits": visits}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        """One row per link: its two nodes, the number of crossings and its weight."""
        c, d = state.compiled.data, state.data
        rows = np.repeat(np.arange(c["indptr"].size - 1), np.diff(c["indptr"]))
        keep = np.flatnonzero(rows < c["indices"])
        return {"node_a": rows[keep], "node_b": c["indices"][keep],
                "crossings": d["crossings"][keep] + d["crossings"][c["rev"][keep]],
                "weight": d["weight"][keep].copy()}

    def run_batch(
        self,
        compiled: Compiled,
        init: InitSpec,
        seeds: NDArray[np.uint64],
        stop: StopSpec,
        *,
        n_grid: int = 0,
        keep_series: bool = False,
        keep_node_times: bool = False,
    ) -> BatchOutput:
        if keep_series or keep_node_times:
            raise ValueError(f"engine {self.code} ensembles return scalars only; "
                             "run single realisations for series and node data")
        c = compiled.data
        n = int(compiled.graph.n_nodes)
        full = self.default_max_steps if stop.max_steps is None else int(stop.max_steps)
        limit = min(MOST_STEPS, full if stop.max_time is None else min(full, int(np.ceil(stop.max_time))))
        out = _batch(np.asarray(seeds, np.uint64), n, _start(init, n), limit, c["indptr"], c["indices"],
                     c["rev"], c["weight0"], c["increment"], c["once"])
        # stop reasons: 1 time-limit, 2 step-limit, 3 size-limit
        cut = 3 if limit == MOST_STEPS and full > MOST_STEPS and (
            stop.max_time is None or stop.max_time > MOST_STEPS) else 1 if limit < full else 2
        size = out.shape[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(limit > 0, out[:, 5] / max(limit, 1), np.nan)
        return BatchOutput(
            scalars={"n_nodes": np.full(size, n, np.int64), "steps": np.full(size, limit, np.int64),
                     "start_node": out[:, 0], "final_node": out[:, 1], "visited_nodes": out[:, 2],
                     "returns_to_start": out[:, 3], "links_crossed": out[:, 4],
                     "most_crossings_of_a_link": out[:, 5], "largest_crossing_share": share},
            stop_reason=np.full(size, cut, np.int64))
