"""Engine E1, rotor walk: a walker steered by arrows that it turns as it passes.

Executes :class:`~unde.spec.RotorWalkRule` specs on an unweighted, connected
:class:`~unde.substrates.static.StaticGraph` (the Eulerian walkers model of
Priezzhev, Dhar, Dhar and Krishnamurthy 1996).  One engine step is one move
of the walker.

Every node j keeps an arrow along one of its tau_j outgoing links, which are
numbered in the order of the nodes they lead to.  A walker on j

1. turns the arrow of j to the next link (after the last comes the first), and
2. leaves j along the arrow.

*Closed graph* (no sink).  The walker never stops.  The run ends when the last
``sum_j tau_j`` moves have used every link in every direction exactly once:
an Euler circuit, which the walker then repeats for ever.

*Open graph* (sink nodes).  A walker that arrives at a sink node leaves the
system, and a new walker is put on a node drawn with equal probability from
the nodes that are not sinks.  The run ends at the step limit.

A single run and an ensemble use the same compiled kernel, :func:`rotor_steps`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, RotorWalkRule
from ..substrates import metrics
from .base import BatchOutput, Compiled, check_nodes
from .rng import randint, seed_state
from .stepped import SteppedEngine, SteppedState

UNVISITED, VISITED, WALKER, SINK = 0, 1, 2, 3
#: most moves one run makes (an engineering limit, not from the source: a single
#: run keeps a row of its series for every move, so a very large step limit
#: would otherwise ask for more memory than there is).  A run that gets this
#: far ends with the reason "size-limit".
MOST_MOVES = 2_000_000


@njit(cache=True)
def rotor_steps(position, n_steps, step0, indptr, indices, arrow, is_sink, turns, last, run, circuit):  # type: ignore[no-untyped-def]
    """Move the walker up to ``n_steps`` times from ``position`` (moves are
    numbered from ``step0 + 1``).

    ``arrow[j]`` is the index (from 0) of the link the arrow of j points along
    and ``turns[j]`` counts how often it was turned; both are updated.  If
    ``last`` is not empty it holds, for every link direction, the number of the
    last move along it, and ``run[0]`` the number of most recent moves that
    used pairwise different link directions; the walk stops when ``run[0]``
    reaches ``circuit`` (if positive).  The walk also stops on a node marked in
    ``is_sink``.  Returns the new position and the number of moves made.
    """
    u = position
    track = last.shape[0] > 0
    for i in range(n_steps):
        k = arrow[u] + 1
        if k == indptr[u + 1] - indptr[u]:
            k = 0
        arrow[u] = k
        turns[u] += 1
        arc = indptr[u] + k
        if track:
            t = step0 + i + 1
            if last[arc] >= t - run[0]:
                run[0] = t - last[arc]
            else:
                run[0] += 1
            last[arc] = t
        u = indices[arc]
        if is_sink[u] or (track and circuit > 0 and run[0] >= circuit):
            return u, i + 1
    return u, n_steps


@njit(cache=True)
def _prepare(rng, start_fixed, free, random_arrows, indptr, arrow):  # type: ignore[no-untyped-def]
    """Draw the start node (unless fixed) from ``free`` and the arrows."""
    start = start_fixed if start_fixed >= 0 else free[randint(rng, free.shape[0])]
    for j in range(arrow.shape[0]):
        arrow[j] = randint(rng, indptr[j + 1] - indptr[j]) if random_arrows else 0
    return start


@njit(cache=True, parallel=True)
def _batch(seeds, n, start_fixed, limit, free, random_arrows, indptr, indices, is_sink, closed):  # type: ignore[no-untyped-def]
    n_real = seeds.shape[0]
    n_arcs = indices.shape[0]
    steps = np.zeros(n_real, np.int64)
    start = np.zeros(n_real, np.int64)
    final = np.zeros(n_real, np.int64)
    visited = np.zeros(n_real, np.int64)
    ended = np.zeros(n_real, np.bool_)
    left = np.zeros(n_real, np.int64)
    born = np.zeros(n_real, np.int64)
    for r in prange(n_real):
        rng = seed_state(seeds[r])
        arrow = np.zeros(n, np.int64)
        turns = np.zeros(n, np.int64)
        u = _prepare(rng, start_fixed, free, random_arrows, indptr, arrow)
        start[r] = u
        last = np.full(n_arcs if closed else 0, -1, np.int64)
        run = np.zeros(1, np.int64)
        done = 0
        while done < limit:
            u, k = rotor_steps(u, limit - done, done, indptr, indices, arrow, is_sink, turns, last, run,
                               n_arcs if closed else 0)
            done += k
            if closed:
                ended[r] = run[0] >= n_arcs
                break
            if is_sink[u]:
                left[r] += 1
                born[r] = done
                u = free[randint(rng, free.shape[0])]
        steps[r], final[r] = done, u
        seen = 0
        for j in range(n):
            if turns[j] > 0 or j == u or j == start[r]:
                seen += 1
        visited[r] = seen
    return steps, start, final, visited, ended, left, born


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


class RotorWalkEngine(SteppedEngine):
    """Engine E1 for rotor walks (see the module docstring)."""

    code = "E1"
    default_max_steps = 200_000
    time_label = "Step"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")
    single_start = True
    allow_directed = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, RotorWalkRule)
        if rule.sink is not None:
            sink = np.asarray(params[rule.sink], dtype=float)
            if np.any(sink != np.floor(sink)) or np.any(sink < 0) or np.unique(sink).size != sink.size:
                raise ValueError(f"{spec.id}: the sink must be a list of distinct node numbers")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, RotorWalkRule)
        n = int(graph.n_nodes)
        if n < 2:
            raise ValueError(f"{spec.id}: the network needs at least two nodes")
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights")
        if int(graph.out_degree.min()) < 1:
            raise ValueError(f"{spec.id}: every node needs at least one link")
        if graph.directed and np.any(graph.out_degree != graph.in_degree):
            raise ValueError(f"{spec.id}: on a directed network every node needs as many incoming "
                             "as outgoing links")
        if not metrics.is_connected(graph):
            raise ValueError(f"{spec.id}: {spec.name} needs a connected network")
        is_sink = np.zeros(n, np.bool_)
        if rule.sink is not None:
            sink = np.asarray(params[rule.sink], dtype=np.int64).ravel()
            if sink.max() >= n:
                raise ValueError(f"{spec.id}: sink node outside the network")
            is_sink[sink] = True
            if is_sink.all():
                raise ValueError(f"{spec.id}: at least one node must not be a sink")
        return {"closed": rule.sink is None, "is_sink": is_sink,
                "free": np.flatnonzero(~is_sink).astype(np.int64),
                "random_arrows": params[rule.arrows] == "random",
                "indptr": np.asarray(graph.indptr, np.int64),
                "indices": np.asarray(graph.indices, np.int64)}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, RotorWalkRule)
        return rule.states if rule.sink is None else (*rule.states, rule.sink_state)

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        extra = "moves since a link was last repeated" if compiled.data["closed"] else "walkers that left"
        return (*self.states(compiled), extra)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = int(state.compiled.graph.n_nodes)
        rng = seed_state(np.uint64(state.seed))
        fixed = _start(init, n)
        if fixed >= 0 and c["is_sink"][fixed]:
            raise ValueError(f"{state.compiled.spec.id}: the walker cannot start on a sink node")
        arrow = np.zeros(n, np.int64)
        start = int(_prepare(rng, fixed, c["free"], c["random_arrows"], c["indptr"], arrow))
        when = np.full(n, np.nan)
        when[start] = 0.0
        state.codes = np.where(c["is_sink"], SINK, UNVISITED).astype(np.int8)
        state.codes[start] = WALKER
        state.data.update(
            rng=rng, start=start, position=start, arrow=arrow, turns=np.zeros(n, np.int64),
            last=np.full(c["indices"].size if c["closed"] else 0, -1, np.int64),
            run=np.zeros(1, np.int64), when=when, seen=1, left=0, born=0,
            ev_step=[], ev_start=[], ev_moves=[], origin=start)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        n_sink = int(c["is_sink"].sum())
        n = int(c["is_sink"].size)
        row = [float(n - n_sink - d["seen"]), float(d["seen"] - 1), 1.0]
        if c["closed"]:
            return [*row, float(d["run"][0])]
        return [*row, float(n_sink), float(d["left"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        n_arcs = int(c["indices"].size)
        old = d["position"]
        u, _done = rotor_steps(old, 1, state.step, c["indptr"], c["indices"], d["arrow"], c["is_sink"],
                               d["turns"], d["last"], d["run"], n_arcs if c["closed"] else 0)
        u = int(u)
        state.time = float(state.step + 1)
        state.codes[old] = VISITED
        if c["is_sink"][u]:
            # the walker leaves; the next one starts on a node that is not a sink
            d["left"] += 1
            d["ev_step"].append(state.step + 1)
            d["ev_start"].append(d["origin"])
            d["ev_moves"].append(state.step + 1 - d["born"])
            u = int(c["free"][randint(d["rng"], c["free"].size)])
            d["origin"], d["born"] = u, state.step + 1
        if state.codes[u] == UNVISITED:
            d["seen"] += 1
            d["when"][u] = state.time
        state.codes[u] = WALKER
        d["position"] = u
        if c["closed"] and d["run"][0] >= n_arcs:
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        out: dict[str, Any] = {
            "n_nodes": int(c["is_sink"].size), "steps": int(state.step),
            "start_node": int(d["start"]), "final_node": int(d["position"]),
            "visited_nodes": int(d["seen"]), "n_link_directions": int(c["indices"].size)}
        if c["closed"]:
            on = bool(d["run"][0] >= c["indices"].size)
            out["on_circuit"] = int(on)
            out["steps_before_circuit"] = int(state.step - c["indices"].size) if on else -1
        else:
            out["walkers_left"] = int(d["left"])
            out["mean_moves_per_walker"] = (float(d["born"]) / d["left"]) if d["left"] else float("nan")
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        target = c["indices"][c["indptr"][:-1] + d["arrow"]]
        return {"final_state": state.codes.copy(), "visit_step": d["when"].copy(),
                "arrow": d["arrow"].copy(), "arrow_points_to": np.where(c["is_sink"], -1, target),
                "exits": d["turns"].copy()}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        if state.compiled.data["closed"]:
            return {}
        return {"step": np.asarray(d["ev_step"], np.int64), "start_node": np.asarray(d["ev_start"], np.int64),
                "moves": np.asarray(d["ev_moves"], np.int64)}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return max(1, int(state.compiled.data["indices"].size) // max(1, n_frames))

    def advance(self, state: SteppedState, stop: StopSpec) -> str:
        """As the base class, with the engine's own ceiling of :data:`MOST_MOVES`."""
        limit = self.default_max_steps if stop.max_steps is None else int(stop.max_steps)
        why = super().advance(state, stop.model_copy(update={"max_steps": min(limit, MOST_MOVES)}))
        if why == "step-limit" and state.step >= MOST_MOVES:
            state.stop_reason = why = "size-limit"
        return why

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
        fixed = _start(init, n)
        if fixed >= 0 and c["is_sink"][fixed]:
            raise ValueError(f"{compiled.spec.id}: the walker cannot start on a sink node")
        full = self.default_max_steps if stop.max_steps is None else int(stop.max_steps)
        limit = min(MOST_MOVES, full if stop.max_time is None else min(full, int(np.ceil(stop.max_time))))
        steps, start, final, visited, ended, left, born = _batch(
            np.asarray(seeds, np.uint64), n, fixed, limit, c["free"], c["random_arrows"],
            c["indptr"], c["indices"], c["is_sink"], c["closed"])
        # stop reasons: 0 absorbed, 1 time-limit, 2 step-limit, 3 size-limit
        cut = 3 if limit == MOST_MOVES and full > MOST_MOVES and (
            stop.max_time is None or stop.max_time > MOST_MOVES) else 1 if limit < full else 2
        scalars: dict[str, NDArray[Any]] = {
            "n_nodes": np.full(steps.size, n, np.int64), "steps": steps, "start_node": start,
            "final_node": final, "visited_nodes": visited,
            "n_link_directions": np.full(steps.size, c["indices"].size, np.int64)}
        if c["closed"]:
            scalars["on_circuit"] = ended.astype(np.int64)
            scalars["steps_before_circuit"] = np.where(ended, steps - c["indices"].size, -1)
        else:
            scalars["walkers_left"] = left
            with np.errstate(divide="ignore", invalid="ignore"):
                scalars["mean_moves_per_walker"] = np.where(left > 0, born / left, np.nan)
        return BatchOutput(scalars=scalars, stop_reason=np.where(ended, 0, cut).astype(np.int64))
