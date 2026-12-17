"""Engine E1, walks with memory: the node2vec walk and the elephant walk.

*Second-order walk* (:class:`~unde.spec.SecondOrderWalkRule`, Grover and
Leskovec 2016, Sec. 3.2): a walker that has just gone from t to v moves to a
neighbour x of v with probability proportional to alpha_pq(t, x) w_vx, where
alpha is 1/p when x = t (distance 0 from t), 1 when x is a neighbour of t
(distance 1) and 1/q otherwise (distance 2).  The first step has no t and
is proportional to w_vx.

*Elephant walk* (:class:`~unde.spec.ElephantWalkRule`, Schuetz and Trimper
2004, rules D1 to D3): on a line of nodes, the first step goes right with
probability q; at step t + 1 a step t' is drawn uniformly from 1..t and
repeated with probability p or reversed with probability 1 - p.  The line is
a ring or a path whose node i is linked to i - 1 and i + 1; the walk's
displacement is counted on the unrolled line, and a walk on a path stops if
it would leave the path.

A single run and an ensemble use the same compiled kernels.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ElephantWalkRule, ModelSpec, SecondOrderWalkRule
from .base import BatchOutput, Compiled, check_nodes
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState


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


def _limit(stop: StopSpec, default: int) -> int:
    limit = default if stop.max_steps is None else int(stop.max_steps)
    if stop.max_time is not None:
        limit = min(limit, int(np.ceil(stop.max_time)))
    return limit


# ======================================================= second-order walk
@njit(cache=True)
def _is_linked(a, b, indptr, indices):  # type: ignore[no-untyped-def]
    """Whether b is a neighbour of a (``indices`` sorted within each row)."""
    lo = indptr[a]
    hi = indptr[a + 1]
    while lo < hi:
        mid = (lo + hi) // 2
        if indices[mid] < b:
            lo = mid + 1
        else:
            hi = mid
    return lo < indptr[a + 1] and indices[lo] == b


@njit(cache=True)
def n2v_step(v, t, inv_p, inv_q, indptr, indices, weights, rng):  # type: ignore[no-untyped-def]
    """One move from v, having come from t (-1 at the first step).  Returns the
    next node, or -1 if v has no neighbour."""
    lo = indptr[v]
    hi = indptr[v + 1]
    if hi == lo:
        return -1
    total = 0.0
    for j in range(lo, hi):
        x = indices[j]
        a = 1.0
        if t >= 0:
            if x == t:
                a = inv_p
            elif not _is_linked(t, x, indptr, indices):
                a = inv_q
        total += a * weights[j]
    r = uniform(rng) * total
    acc = 0.0
    for j in range(lo, hi):
        x = indices[j]
        a = 1.0
        if t >= 0:
            if x == t:
                a = inv_p
            elif not _is_linked(t, x, indptr, indices):
                a = inv_q
        acc += a * weights[j]
        if r < acc:
            return x
    return indices[hi - 1]


@njit(cache=True, parallel=True)
def _n2v_batch(seeds, n, start_fixed, limit, inv_p, inv_q, indptr, indices, weights):  # type: ignore[no-untyped-def]
    n_real = seeds.shape[0]
    start = np.zeros(n_real, np.int64)
    final = np.zeros(n_real, np.int64)
    before = np.full(n_real, -1, np.int64)
    length = np.zeros(n_real, np.int64)
    distinct = np.zeros(n_real, np.int64)
    for r in prange(n_real):
        rng = seed_state(seeds[r])
        u = start_fixed if start_fixed >= 0 else randint(rng, n)
        start[r] = u
        seen = np.zeros(n, np.bool_)
        seen[u] = True
        count = 1
        t = -1
        done = 0
        for _ in range(limit):
            x = n2v_step(u, t, inv_p, inv_q, indptr, indices, weights, rng)
            if x < 0:
                break
            t = u
            u = x
            done += 1
            if not seen[u]:
                seen[u] = True
                count += 1
        final[r], before[r], length[r], distinct[r] = u, t, done, count
    return start, final, before, length, distinct


class SecondOrderWalkEngine(SteppedEngine):
    """Engine E1 for the node2vec walk (see the module docstring)."""

    code = "E1"
    default_max_steps = 10_000
    time_label = "Step"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")
    single_start = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SecondOrderWalkRule)
        for name in (rule.return_param, rule.inout_param):
            if not float(params[name]) > 0.0:
                raise ValueError(f"{spec.id}: {name} must be positive")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, SecondOrderWalkRule)
        if graph.n_nodes < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        indptr = np.asarray(graph.indptr, np.int64)
        indices = np.asarray(graph.indices, np.int64)
        weights = (np.ones(indices.size) if graph.weights is None
                   else np.asarray(graph.weights, np.float64))
        if np.any(weights <= 0):
            raise ValueError(f"{spec.id}: link weights must be positive")
        for u in range(graph.n_nodes):  # the distance test needs sorted rows
            row = slice(indptr[u], indptr[u + 1])
            order = np.argsort(indices[row], kind="stable")
            indices[row] = indices[row][order]
            weights[row] = weights[row][order]
        return {"inv_p": 1.0 / float(params[rule.return_param]),
                "inv_q": 1.0 / float(params[rule.inout_param]),
                "indptr": indptr, "indices": indices, "weights": weights}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("node", "distinct nodes visited", "distance from start")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        import scipy.sparse.csgraph as csgraph

        graph = state.compiled.graph
        n = graph.n_nodes
        rng = seed_state(np.uint64(state.seed))
        start = _start(init, n)
        if start < 0:
            start = int(randint(rng, n))
        visits = np.zeros(n, np.int64)
        visits[start] = 1
        dist = csgraph.shortest_path(graph.to_scipy(), method="D", directed=False, unweighted=True,
                                     indices=start)
        state.data.update(rng=rng, start=start, position=start, previous=-1, visits=visits,
                          path=[start], distance=np.asarray(dist, np.float64))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(d["position"]), float(np.count_nonzero(d["visits"])),
                float(d["distance"][d["position"]])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        x = n2v_step(d["position"], d["previous"], c["inv_p"], c["inv_q"], c["indptr"],
                     c["indices"], c["weights"], d["rng"])
        if x < 0:
            return "absorbed"
        d["previous"], d["position"] = d["position"], int(x)
        d["visits"][x] += 1
        d["path"].append(int(x))
        state.time = float(state.step + 1)
        return None

    def advance(self, state: SteppedState, stop: StopSpec) -> str:
        """As the base class, except that a walker on a node without neighbours
        has ended before the step, which is not counted."""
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
        return {"n_nodes": int(d["visits"].size), "length": int(state.step),
                "start_node": int(d["start"]), "final_node": int(d["position"]),
                "previous_node": int(d["previous"]),
                "distinct_visited": int(np.count_nonzero(d["visits"]))}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"visits": state.data["visits"].copy()}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"walk": np.asarray(state.data["path"], np.int64)}

    def run_batch(self, compiled: Compiled, init: InitSpec, seeds: NDArray[np.uint64], stop: StopSpec,
                  *, n_grid: int = 0, keep_series: bool = False,
                  keep_node_times: bool = False) -> BatchOutput:
        if keep_series or keep_node_times:
            raise ValueError(f"engine {self.code} ensembles return scalars only; "
                             "run single realisations for series and node data")
        c = compiled.data
        n = int(compiled.graph.n_nodes)
        limit = _limit(stop, self.default_max_steps)
        start, final, before, length, distinct = _n2v_batch(
            np.asarray(seeds, np.uint64), n, _start(init, n), limit, c["inv_p"], c["inv_q"],
            c["indptr"], c["indices"], c["weights"])
        cut = 1 if stop.max_time is not None and limit < (
            self.default_max_steps if stop.max_steps is None else int(stop.max_steps)) else 2
        reason = np.where(length < limit, 0, cut).astype(np.int64)
        return BatchOutput(
            scalars={"n_nodes": np.full(length.size, n, np.int64), "length": length,
                     "start_node": start, "final_node": final, "previous_node": before,
                     "distinct_visited": distinct},
            stop_reason=reason)


# ============================================================ elephant walk
@njit(cache=True)
def elephant_steps(sigma, t0, n_steps, p, q, rng):  # type: ignore[no-untyped-def]
    """Fill ``sigma[t0:t0 + n_steps]`` (sigma[k] is step k + 1) by rules D1 to
    D3; returns the change of the displacement."""
    dx = 0
    for k in range(t0, t0 + n_steps):
        if k == 0:
            s = 1 if uniform(rng) < q else -1
        else:
            s = sigma[randint(rng, k)]
            if uniform(rng) >= p:
                s = -s
        sigma[k] = s
        dx += s
    return dx


@njit(cache=True, parallel=True)
def _erw_batch(seeds, n, start_fixed, ring, limit, p, q):  # type: ignore[no-untyped-def]
    """Displacement after ``limit`` steps, or when the walk would leave the
    path (``ring`` False)."""
    n_real = seeds.shape[0]
    start = np.zeros(n_real, np.int64)
    x = np.zeros(n_real, np.int64)
    x1 = np.zeros(n_real, np.int64)
    length = np.zeros(n_real, np.int64)
    left = np.zeros(n_real, np.bool_)
    for r in prange(n_real):
        rng = seed_state(seeds[r])
        s0 = start_fixed if start_fixed >= 0 else randint(rng, n)
        start[r] = s0
        sigma = np.zeros(max(limit, 1), np.int64)
        pos = 0
        done = 0
        for k in range(limit):
            dx = elephant_steps(sigma, k, 1, p, q, rng)
            if not ring and (s0 + pos + dx < 0 or s0 + pos + dx > n - 1):
                left[r] = True
                break
            pos += dx
            done += 1
        x[r] = pos
        x1[r] = sigma[0] if done > 0 else 0
        length[r] = done
    return start, x, x1, length, left


def _line(graph: Any) -> tuple[int, bool]:
    """(n, is_ring) if node i of ``graph`` is linked exactly to i - 1 and i + 1
    (on a ring also n - 1 to 0); raises otherwise."""
    n = int(graph.n_nodes)
    indptr = np.asarray(graph.indptr)
    indices = np.asarray(graph.indices)
    rows = [set(indices[indptr[u]:indptr[u + 1]].tolist()) for u in range(n)]
    ring = n >= 3 and all(rows[u] == {(u - 1) % n, (u + 1) % n} for u in range(n))
    if ring:
        return n, True
    if n >= 2 and all(rows[u] == ({u - 1} if u > 0 else set()) | ({u + 1} if u < n - 1 else set())
                      for u in range(n)):
        return n, False
    raise ValueError("the elephant walk runs on a line of nodes: a ring or a path whose node i is "
                     "linked to i - 1 and i + 1 (for example unde.substrates.ring(n) or path(n))")


class ElephantWalkEngine(SteppedEngine):
    """Engine E1 for the elephant random walk (see the module docstring)."""

    code = "E1"
    default_max_steps = 10_000
    time_label = "Step"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")
    single_start = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ElephantWalkRule)
        for name in (rule.memory_param, rule.first_param):
            if not 0.0 <= float(params[name]) <= 1.0:
                raise ValueError(f"{spec.id}: {name} must be a probability")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ElephantWalkRule)
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights")
        try:
            n, is_ring = _line(graph)
        except ValueError as exc:
            raise ValueError(f"{spec.id}: {exc}") from None
        return {"p": float(params[rule.memory_param]), "q": float(params[rule.first_param]),
                "n": n, "ring": is_ring}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("displacement", "node")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = seed_state(np.uint64(state.seed))
        start = _start(init, c["n"])
        if start < 0:
            start = int(randint(rng, c["n"]))
        state.data.update(rng=rng, start=start, x=0, sigma=np.zeros(1024, np.int64))

    def _node(self, state: SteppedState) -> int:
        c, d = state.compiled.data, state.data
        return int((d["start"] + d["x"]) % c["n"])

    def _row(self, state: SteppedState) -> list[float]:
        return [float(state.data["x"]), float(self._node(state))]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        k = state.step
        if k >= d["sigma"].size:
            d["sigma"] = np.concatenate([d["sigma"], np.zeros(d["sigma"].size, np.int64)])
        save = int(d["sigma"][k])
        dx = int(elephant_steps(d["sigma"], k, 1, c["p"], c["q"], d["rng"]))
        if not c["ring"] and not 0 <= d["start"] + d["x"] + dx < c["n"]:
            d["sigma"][k] = save
            return "absorbed"
        d["x"] += dx
        state.time = float(k + 1)
        return None

    advance = SecondOrderWalkEngine.advance

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        return {"length": int(state.step), "start_node": int(d["start"]),
                "final_node": self._node(state), "displacement": int(d["x"]),
                "first_step": int(d["sigma"][0]) if state.step > 0 else 0,
                "left_the_path": int(state.stop_reason == "absorbed")}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"steps": state.data["sigma"][:state.step].copy()}

    def run_batch(self, compiled: Compiled, init: InitSpec, seeds: NDArray[np.uint64], stop: StopSpec,
                  *, n_grid: int = 0, keep_series: bool = False,
                  keep_node_times: bool = False) -> BatchOutput:
        if keep_series or keep_node_times:
            raise ValueError(f"engine {self.code} ensembles return scalars only; "
                             "run single realisations for series and node data")
        c = compiled.data
        limit = _limit(stop, self.default_max_steps)
        starts, x, x1, length, left = _erw_batch(np.asarray(seeds, np.uint64), c["n"],
                                                 _start(init, c["n"]), c["ring"], limit, c["p"], c["q"])
        cut = 1 if stop.max_time is not None and limit < (
            self.default_max_steps if stop.max_steps is None else int(stop.max_steps)) else 2
        reason = np.where(left, 0, cut).astype(np.int64)
        return BatchOutput(
            scalars={"length": length, "start_node": starts, "final_node": (starts + x) % c["n"],
                     "displacement": x, "first_step": x1, "left_the_path": left.astype(np.int64)},
            stop_reason=reason)
