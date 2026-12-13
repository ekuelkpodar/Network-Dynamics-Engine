"""Engine E10, fast marching: the first arrival time of a front on a lattice.

Executes :class:`~unde.spec.FastMarchingRule` specs (Sethian 1996) on a graph
made by ``unde.substrates.lattice`` with two or three sides.  A front moves
normal to itself with a positive speed F that depends only on position; the
time T at which it first reaches a point satisfies the Eikonal equation
|grad T| F = 1 (the source's Eq. 6).  On the lattice, with spacing h, T solves
the upwind difference equation of the source's Eqs. (8) and (9),

    sum over the axes of max(T - T_a, T - T_b, 0)^2 = (h / F)^2,

T_a and T_b being the values at the two neighbours along the axis (a
neighbour that does not exist, beyond an open side, contributes nothing).

The method (the source's Sec. 3.2).  Points are *alive* (accepted, value
final), in the *narrow band* (a trial value) or *far away* (T infinite).

1. The points of the initial front are alive with T = 0.  Their neighbours
   form the narrow band, with the values the difference equation gives them
   (h / F next to a flat front, as in the source).
2. The point of the narrow band with the smallest T becomes alive.
3. Its neighbours that are not alive join the narrow band, and their values
   are recomputed from the difference equation, taking the largest solution.
4. Back to 2, until the narrow band is empty.

One engine step is one accepted point, and the time of the run is its arrival
time, which never decreases (the source's Sec. 4).  The narrow band is kept in
a binary heap (Sec. 4.1); a value that is lowered is entered again and the
outdated entry is skipped when it comes up.

The value at a point is computed from the current values of all its
neighbours, whether alive or still trial, as in the source's proof (its
Eq. 10 uses a trial value B).  Using the alive ones only gives the same final
values: both satisfy the difference equation at every point, and that equation
has one solution.
"""

from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import FastMarchingRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

FAR, BAND, ALIVE = 0, 1, 2

Ints = NDArray[np.int64]
Floats = NDArray[np.float64]


def lattice_neighbours(graph: Any) -> tuple[tuple[int, ...], Ints, Ints]:
    """Side lengths of a lattice graph and, for every axis d and node i, the
    neighbour of i one step down (``lower[d, i]``) and up (``upper[d, i]``)
    that axis, -1 where there is none.

    Node i has the coordinates (i mod s_0, (i div s_0) mod s_1, ...), the
    numbering of ``unde.substrates.lattice``.  Raises ``ValueError`` unless
    the graph was made by that generator with two or three sides and its links
    are exactly the lattice's.
    """
    spec = getattr(graph, "spec", None)
    shape = tuple(int(s) for s in spec.args.get("shape", [])) if (
        spec is not None and spec.generator == "lattice") else ()
    if len(shape) not in (2, 3) or min(shape, default=0) < 2:
        raise ValueError("fast marching runs on a square or cubic lattice: build the graph with "
                         "lattice([a, b]) or lattice([a, b, c]), every side at least 2")
    assert spec is not None
    periodic = bool(spec.args.get("periodic", True))
    n = int(np.prod(shape))
    index = np.arange(n, dtype=np.int64)
    lower = np.full((len(shape), n), -1, np.int64)
    upper = np.full((len(shape), n), -1, np.int64)
    stride = 1
    for d, side in enumerate(shape):
        x = (index // stride) % side
        down = np.where(x > 0, index - stride, index + (side - 1) * stride)
        up = np.where(x < side - 1, index + stride, index - (side - 1) * stride)
        if not periodic:
            down[x == 0] = -1
            up[x == side - 1] = -1
        elif side == 2:
            # the two points of a side of length 2 are joined by one link
            up, down = np.where(x == 0, index + stride, -1), np.where(x == 1, index - stride, -1)
        lower[d], upper[d] = down, up
        stride *= side
    pairs = np.concatenate([lower.ravel(), upper.ravel()])
    rows = np.tile(index, 2 * len(shape))
    mine = np.unique(rows[pairs >= 0] * n + pairs[pairs >= 0])
    theirs = np.repeat(index, np.diff(graph.indptr)) * n + np.asarray(graph.indices, np.int64)
    if int(graph.n_nodes) != n or graph.directed or not np.array_equal(mine, np.sort(theirs)):
        raise ValueError("the graph's links are not those of the lattice it is described as")
    return shape, lower, upper


@njit(cache=True)
def upwind_value(node, times, lower, upper, cost):  # type: ignore[no-untyped-def]
    """The value T at ``node`` that solves
    sum over the axes of max(T - a_d, 0)^2 = cost^2, a_d being the smaller of
    the values of ``times`` at the two neighbours along axis d (infinite when
    neither exists or both are infinite).  The left side grows with T from 0,
    so there is one solution above the smallest a_d; it is the largest root of
    the quadratic in the axes that take part.  Infinite when no neighbour has
    a finite value."""
    dims = lower.shape[0]
    a = np.empty(dims)
    m = 0
    for d in range(dims):
        best = np.inf
        i = lower[d, node]
        if i >= 0 and times[i] < best:
            best = times[i]
        i = upper[d, node]
        if i >= 0 and times[i] < best:
            best = times[i]
        if best < np.inf:
            a[m] = best
            m += 1
    if m == 0:
        return np.inf
    a[:m].sort()
    t = a[0] + cost
    total = a[0]
    squares = a[0] * a[0]
    for j in range(1, m):
        if t <= a[j]:
            break
        total += a[j]
        squares += a[j] * a[j]
        k = j + 1
        disc = total * total - k * (squares - cost * cost)
        t = (total + math.sqrt(max(disc, 0.0))) / k
    return t


@njit(cache=True)
def refresh_neighbours(node, times, tag, lower, upper, cost, out_node, out_time):  # type: ignore[no-untyped-def]
    """Recompute the neighbours of the newly accepted ``node`` that are not
    alive, move the far-away ones into the narrow band, and list them with
    their new values.  Returns how many were listed and how many of them
    were far away before."""
    count = 0
    joined = 0
    for d in range(lower.shape[0]):
        for side in range(2):
            v = lower[d, node] if side == 0 else upper[d, node]
            if v < 0 or tag[v] == 2:
                continue
            if tag[v] == 0:
                joined += 1
                tag[v] = 1
            times[v] = upwind_value(v, times, lower, upper, cost[v])
            out_node[count] = v
            out_time[count] = times[v]
            count += 1
    return count, joined


class FastMarchingEngine(SteppedEngine):
    """Engine E10 for arrival times by fast marching (see the module docstring)."""

    code = "E10"
    default_max_steps = 50_000_000
    time_label = "Arrival time"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")

    def init_modes_for(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, FastMarchingRule)
        return () if rule.front == "row" else self.init_modes

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, FastMarchingRule)
        speed = np.asarray(params[rule.speed], np.float64)
        if speed.ndim > 1 or not (np.all(np.isfinite(speed)) and np.all(speed > 0)):
            raise ValueError(f"{spec.id}: {rule.speed} must be greater than 0 (one value, or one per node)")
        h = float(params[rule.spacing])
        if not (np.isfinite(h) and h > 0):
            raise ValueError(f"{spec.id}: {rule.spacing} must be greater than 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, FastMarchingRule)
        try:
            shape, lower, upper = lattice_neighbours(graph)
        except ValueError as exc:
            raise ValueError(f"{spec.id}: {exc}") from None
        n = int(graph.n_nodes)
        speed = np.asarray(params[rule.speed], np.float64)
        if speed.ndim == 1 and speed.size not in (1, n):
            raise ValueError(f"{spec.id}: {rule.speed} needs one value or one per node ({n}), got {speed.size}")
        speed = np.broadcast_to(speed.ravel() if speed.ndim else speed, (n,)).astype(np.float64)
        h = float(params[rule.spacing])
        last = int(np.prod(shape[:-1]))
        return {"shape": shape, "lower": lower, "upper": upper, "cost": h / speed, "speed": speed,
                "row": np.arange(last, dtype=np.int64) if rule.front == "row" else None}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, FastMarchingRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return self.states(compiled)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, d = state.compiled.data, state.data
        n = int(state.compiled.graph.n_nodes)
        front = c["row"] if c["row"] is not None else choose_nodes(init, n, generator(state.seed))
        times = np.full(n, np.inf)
        times[front] = 0.0
        codes = np.zeros(n, np.int8)
        codes[front] = ALIVE
        order = np.full(n, -1, np.int64)
        order[front] = 0
        state.codes = codes
        d.update(times=times, order=order, heap=[], counts=[n - int(front.size), 0, int(front.size)],
                 out_node=np.empty(2 * c["lower"].shape[0], np.int64),
                 out_time=np.empty(2 * c["lower"].shape[0], np.float64), front=np.asarray(front, np.int64))
        # Step 1(b) of the source: every neighbour of the starting set gets its
        # value from the alive points alone (dy / F behind a flat row), so the
        # starting values do not depend on the order the points are listed in.
        lower, upper, cost = c["lower"], c["upper"], c["cost"]
        near = np.concatenate([lower[:, front].ravel(), upper[:, front].ravel()])
        near = np.unique(near[near >= 0])
        near = near[codes[near] != ALIVE]
        values = [float(upwind_value(int(x), times, lower, upper, float(cost[x]))) for x in near]
        codes[near] = BAND
        times[near] = values
        d["counts"][0] -= int(near.size)
        d["counts"][1] += int(near.size)
        d["heap"].extend(zip(values, (int(x) for x in near), strict=True))
        heapq.heapify(d["heap"])

    def _refresh(self, state: SteppedState, u: int) -> None:
        """Step 3 of the method for the newly alive point ``u``."""
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        count, joined = refresh_neighbours(u, d["times"], state.codes, c["lower"], c["upper"], c["cost"],
                                           d["out_node"], d["out_time"])
        d["counts"][0] -= joined
        d["counts"][1] += joined
        for k in range(int(count)):
            heapq.heappush(d["heap"], (float(d["out_time"][k]), int(d["out_node"][k])))

    def _next(self, state: SteppedState) -> tuple[float, int] | None:
        """The narrow-band point with the smallest value (left on the heap), or ``None``."""
        d = state.data
        heap, times, codes = d["heap"], d["times"], state.codes
        assert codes is not None
        while heap:
            value, x = heap[0]
            if codes[x] == BAND and value == times[x]:
                return value, x
            heapq.heappop(heap)
        return None

    def _accept(self, state: SteppedState) -> None:
        d = state.data
        assert state.codes is not None
        value, x = heapq.heappop(d["heap"])
        state.codes[x] = ALIVE
        d["counts"][1] -= 1
        d["counts"][2] += 1
        d["order"][x] = state.step + 1
        state.time = float(value)
        self._refresh(state, x)

    def _row(self, state: SteppedState) -> list[float]:
        return [float(x) for x in state.data["counts"]]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        if self._next(state) is None:
            return "absorbed"
        self._accept(state)
        return None

    def advance(self, state: SteppedState, stop: StopSpec) -> str:
        """Accept points until the narrow band is empty, the step limit, or the
        next point would arrive after ``max_time`` (it is then left in the
        narrow band)."""
        limit = self.default_max_steps if stop.max_steps is None else int(stop.max_steps)
        if state.stop_reason in ("step-limit", "time-limit"):
            state.stop_reason = None
        while state.stop_reason is None:
            nxt = self._next(state)
            if nxt is None:
                state.stop_reason = "absorbed"
                break
            if state.step >= limit:
                return "step-limit"
            if stop.max_time is not None and nxt[0] > stop.max_time:
                return "time-limit"
            self._accept(state)
            state.step += 1
            self._record(state)
        return state.stop_reason

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return max(1, int(state.compiled.graph.n_nodes) // max(1, n_frames))

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        times = d["times"]
        assert state.codes is not None
        alive = state.codes == ALIVE
        n = int(times.size)
        return {"n_nodes": n, "n_alive": int(d["counts"][2]), "alive_fraction": d["counts"][2] / n,
                "n_narrow_band": int(d["counts"][1]), "front_time": float(state.time),
                "mean_arrival_time": float(times[alive].mean()),
                "largest_arrival_time": float(times[alive].max())}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        assert state.codes is not None
        alive = state.codes == ALIVE
        return {"final_state": state.codes.copy(), "arrival_time": np.where(alive, d["times"], np.nan),
                "trial_time": np.where(state.codes == BAND, d["times"], np.nan),
                "acceptance_order": d["order"].copy(), "speed": state.compiled.data["speed"].copy()}
