"""Engine E1, self-avoiding walk: one walker that never occupies a node twice.

Executes :class:`~unde.spec.SelfAvoidingWalkRule` specs on an undirected,
unweighted :class:`~unde.substrates.static.StaticGraph`.  One engine step is
one step of the walk.

Two ways of growing the walk (Herrero 2005, Sec. II):

* *kinetic growth*: the next node is drawn with equal probability from the
  unvisited neighbours of the walker's node; the walk ends when there is none
  (its length is then the attrition length L);
* *non-reversal*: the next node is drawn with equal probability from the
  neighbours other than the node the walker just left (from all neighbours at
  the first step); if that node was visited before, the walk ends without
  moving (its length is then the self-intersection length l).

The length of a walk is the number of steps it made.  A single run and an
ensemble use the same compiled kernel, :func:`grow`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse.csgraph as csgraph
from numba import njit, prange
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SelfAvoidingWalkRule
from .base import BatchOutput, Compiled, check_nodes
from .rng import randint, seed_state
from .stepped import SteppedEngine, SteppedState

UNVISITED, VISITED, WALKER = 0, 1, 2


@njit(cache=True)
def grow(position, previous, n_steps, kinetic, indptr, indices, visited, rng):  # type: ignore[no-untyped-def]
    """Take up to ``n_steps`` steps from ``position`` (``previous`` is the node
    the walker came from, -1 at the start).  ``visited`` is updated.  Returns
    the new position, the node before it, the number of steps made and whether
    the walk has ended (it could not, or was not allowed to, continue)."""
    u = position
    prev = previous
    for done in range(n_steps):
        lo = indptr[u]
        hi = indptr[u + 1]
        nxt = -1
        if kinetic:
            free = 0
            for j in range(lo, hi):
                if not visited[indices[j]]:
                    free += 1
            if free == 0:
                return u, prev, done, True
            k = randint(rng, free)
            for j in range(lo, hi):
                if not visited[indices[j]]:
                    if k == 0:
                        nxt = indices[j]
                        break
                    k -= 1
        else:
            open_ = 0
            for j in range(lo, hi):
                if indices[j] != prev:
                    open_ += 1
            if open_ == 0:
                return u, prev, done, True
            k = randint(rng, open_)
            for j in range(lo, hi):
                if indices[j] != prev:
                    if k == 0:
                        nxt = indices[j]
                        break
                    k -= 1
            if visited[nxt]:
                return u, prev, done, True
        visited[nxt] = True
        prev = u
        u = nxt
    return u, prev, n_steps, False


@njit(cache=True, parallel=True)
def _batch(seeds, n, start_fixed, limit, kinetic, indptr, indices):  # type: ignore[no-untyped-def]
    n_real = seeds.shape[0]
    length = np.zeros(n_real, np.int64)
    start = np.zeros(n_real, np.int64)
    final = np.zeros(n_real, np.int64)
    ended = np.zeros(n_real, np.bool_)
    for r in prange(n_real):
        rng = seed_state(seeds[r])
        s0 = start_fixed if start_fixed >= 0 else randint(rng, n)
        visited = np.zeros(n, np.bool_)
        visited[s0] = True
        u, _prev, done, over = grow(s0, -1, limit, kinetic, indptr, indices, visited, rng)
        length[r], start[r], final[r], ended[r] = done, s0, u, over
    return length, start, final, ended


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


class SelfAvoidingWalkEngine(SteppedEngine):
    """Engine E1 for self-avoiding walks (see the module docstring)."""

    code = "E1"
    default_max_steps = 1_000_000
    time_label = "Step"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")
    single_start = True

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, SelfAvoidingWalkRule)
        if graph.n_nodes < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights")
        if rule.growth == "non-reversal" and int(graph.out_degree.min()) < 2:
            raise ValueError(f"{spec.id}: the non-reversal walk needs every node to have at least two "
                             "neighbours (at a node with one it could only turn back)")
        return {"kinetic": rule.growth == "kinetic", "indptr": np.asarray(graph.indptr, np.int64),
                "indices": np.asarray(graph.indices, np.int64)}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, SelfAvoidingWalkRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*self.states(compiled), "separation from start")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        graph = state.compiled.graph
        n = graph.n_nodes
        rng = seed_state(np.uint64(state.seed))
        start = _start(init, n)
        if start < 0:
            start = int(randint(rng, n))
        visited = np.zeros(n, np.bool_)
        visited[start] = True
        when = np.full(n, np.nan)
        when[start] = 0.0
        separation = csgraph.shortest_path(graph.to_scipy(), method="D", directed=False,
                                           unweighted=True, indices=start)
        state.codes = np.zeros(n, np.int8)
        state.codes[start] = WALKER
        state.data.update(rng=rng, start=start, position=start, previous=-1, visited=visited,
                          when=when, separation=np.asarray(separation, np.float64))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        assert state.codes is not None
        seen = int(np.count_nonzero(d["visited"]))
        return [float(state.codes.size - seen), float(seen - 1), 1.0,
                float(d["separation"][d["position"]])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        u, prev, done, over = grow(d["position"], d["previous"], 1, c["kinetic"], c["indptr"],
                                   c["indices"], d["visited"], d["rng"])
        if over:
            return "absorbed"
        assert done == 1
        state.codes[d["position"]] = VISITED
        state.codes[u] = WALKER
        d["position"], d["previous"] = int(u), int(prev)
        state.time = float(state.step + 1)
        d["when"][u] = state.time
        return None

    def advance(self, state: SteppedState, stop: StopSpec) -> str:
        """As the base class, except that the attempt on which the walk ends is
        not a step: it is neither counted nor recorded."""
        limit = self.default_max_steps if stop.max_steps is None else int(stop.max_steps)
        if state.stop_reason in ("step-limit", "time-limit"):
            state.stop_reason = None
        while state.stop_reason is None:
            if state.step >= limit:
                return "step-limit"
            if stop.max_time is not None and state.time >= stop.max_time:
                return "time-limit"
            why = self._step(state, stop)
            if why is not None:
                state.stop_reason = why
                break
            state.step += 1
            self._record(state)
        return state.stop_reason

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        assert state.codes is not None
        return {"n_nodes": int(state.codes.size), "length": int(state.step),
                "start_node": int(d["start"]), "final_node": int(d["position"]),
                "ended": int(state.stop_reason == "absorbed")}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "visit_step": d["when"].copy()}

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
        limit = self.default_max_steps if stop.max_steps is None else int(stop.max_steps)
        if stop.max_time is not None:
            limit = min(limit, int(np.ceil(stop.max_time)))
        length, start, final, ended = _batch(np.asarray(seeds, np.uint64), n, _start(init, n), limit,
                                             c["kinetic"], c["indptr"], c["indices"])
        # stop reasons: 0 absorbed, 1 time-limit, 2 step-limit
        cut = 1 if stop.max_time is not None and limit < (
            self.default_max_steps if stop.max_steps is None else int(stop.max_steps)) else 2
        reason = np.where(ended, 0, cut).astype(np.int64)
        return BatchOutput(
            scalars={"n_nodes": np.full(length.size, n, np.int64), "length": length,
                     "start_node": start, "final_node": final, "ended": ended.astype(np.int64)},
            stop_reason=reason)
