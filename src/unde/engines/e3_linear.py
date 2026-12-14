"""Engine E3: linear operator.

Executes :class:`~unde.spec.LinearRule` specs with sparse matrices:

* ``iterate``  x(n+1) = gain * M x(n) + source_gain * x(0)
* ``flow``     dx/dt = -rate * M x (or +rate * M x), advanced with the action of the
  matrix exponential
* ``walker``   a sampled walker trajectory (a Numba kernel)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numba import njit, prange
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import LinearRule, ModelSpec
from ..substrates import metrics
from ..substrates.static import StaticGraph
from .base import STOP_REASONS, BatchOutput, Compiled, check_nodes
from .e3_arcs import (
    arc_iterate,
    arc_operators,
    check_no_return,
    walk_no_return,
    walk_no_return_batch,
)
from .rng import randint, seed_state, uniform
from .walk_weights import require_simple, reweighted

_CHOICE = {"random-walk": "T-left", "row": "W-row", "symmetric": "W-sym"}
#: iteration stops when the L1 change of one step falls below TOL * max(1, |x|_1)
TOL = 1e-13
#: a growing flow is refused when exp(rate * time * |M|) could exceed exp(this)
_MAX_EXPONENT = 700.0


def build_operator(graph: StaticGraph, name: str) -> sp.csr_array:
    """The matrix M for a named operator (see :class:`~unde.spec.LinearRule`)."""
    if name == "T-left":
        return sp.csr_array(metrics.transition_matrix(graph).T)
    if name == "W-row":
        return metrics.transition_matrix(graph)
    if name == "W-sym":
        s = graph.out_strength
        if graph.directed:
            raise ValueError("the symmetric normalisation needs an undirected graph")
        if np.any(s == 0):
            raise ValueError("symmetric normalisation undefined: some nodes have no edges")
        d = sp.diags_array(1.0 / np.sqrt(s))
        return sp.csr_array(d @ graph.to_scipy() @ d)
    if name == "L-left":
        return sp.csr_array(metrics.laplacian(graph).T)
    if name == "A-left":
        return sp.csr_array(graph.to_scipy().T)
    raise KeyError(f"unknown operator {name!r}")


def holdings_operator(graph: StaticGraph, leverage: Any, impact: Any) -> tuple[sp.csr_array, sp.csr_array]:
    """The matrices of the ``holdings`` operator (see :class:`~unde.spec.LinearRule`).

    Returns ``(step, start)``.  With H the weighted adjacency matrix (H[i, k]
    the amount holder i has of k), a the out-strengths and W = diag(1/a) H the
    holders' portfolio weights, ``step = (I + W) diag(impact) H^T diag(leverage)``
    and ``start = I + W``.  ``leverage`` is read at the holders and ``impact``
    at the things held; each is one number or one number per node.
    """
    n = graph.n_nodes
    if not graph.directed:
        raise ValueError("a holdings network needs directed links, from each holder to what it holds")
    h = sp.csr_array(graph.to_scipy().astype(np.float64))
    if h.nnz and h.data.min() < 0:
        raise ValueError("amounts held (link weights) must not be negative")
    out = np.asarray(h.sum(axis=1), np.float64).ravel()
    held = np.asarray(h.sum(axis=0), np.float64).ravel()
    if np.any((out > 0) & (held > 0)):
        raise ValueError("a node of a holdings network either holds or is held, not both")
    vectors = []
    for name, value in (("leverage", leverage), ("price impact", impact)):
        arr = np.asarray(value, np.float64)
        if arr.ndim == 0:
            arr = np.full(n, float(arr))
        elif arr.shape != (n,):
            raise ValueError(f"{name} must be one number or one number per node ({n} nodes, got {arr.size})")
        vectors.append(arr)
    inv = np.zeros(n)
    inv[out > 0] = 1.0 / out[out > 0]
    start = sp.eye_array(n, format="csr") + sp.diags_array(inv) @ h
    sold = sp.diags_array(vectors[1]) @ h.T @ sp.diags_array(vectors[0])
    return sp.csr_array(start @ sold), sp.csr_array(start)


def _coefficient(expr: str, params: dict[str, Any]) -> float:
    expr = expr.strip()
    if expr.startswith("1-"):
        return 1.0 - float(params[expr[2:]])
    if expr in params:
        return float(params[expr])
    return float(expr)


@njit(cache=True)
def _walk(pos, start, step0, n_steps, restart, indptr, indices, weights, weighted, visits, first, path, rng):  # type: ignore[no-untyped-def]
    """Take ``n_steps`` steps from ``pos`` (steps numbered from ``step0 + 1``).

    With probability ``restart`` a step jumps to ``start``; otherwise the walker
    moves to an out-neighbour chosen with probability proportional to edge
    weight.  ``visits`` and ``first`` (first-visit step, -1 if never) are
    updated; positions are written to ``path`` if it is long enough.
    """
    u = pos
    for i in range(n_steps):
        if restart > 0.0 and uniform(rng) < restart:
            u = start
        else:
            lo = indptr[u]
            hi = indptr[u + 1]
            if weighted:
                tot = 0.0
                for j in range(lo, hi):
                    tot += weights[j]
                x = uniform(rng) * tot
                acc = 0.0
                nxt = indices[hi - 1]
                for j in range(lo, hi):
                    acc += weights[j]
                    if x < acc:
                        nxt = indices[j]
                        break
                u = nxt
            else:
                u = indices[lo + randint(rng, hi - lo)]
        visits[u] += 1
        if first[u] < 0:
            first[u] = step0 + i + 1
        if i < path.shape[0]:
            path[i] = u
    return u


@njit(cache=True, parallel=True)
def _walk_batch(seeds, n, start_fixed, n_steps, restart, indptr, indices, weights, weighted, keep_node):  # type: ignore[no-untyped-def]
    n_real = seeds.shape[0]
    total = np.zeros(n, np.int64)
    final = np.zeros(n_real, np.int64)
    start = np.zeros(n_real, np.int64)
    distinct = np.zeros(n_real, np.int64)
    node = np.full((n_real if keep_node else 1, n if keep_node else 1), np.nan, np.float32)
    for r in prange(n_real):
        rng = seed_state(seeds[r])
        s0 = start_fixed if start_fixed >= 0 else randint(rng, n)
        visits = np.zeros(n, np.int64)
        first = np.full(n, -1, np.int64)
        visits[s0] = 1
        first[s0] = 0
        final[r] = _walk(s0, s0, 0, n_steps, restart, indptr, indices, weights, weighted,
                         visits, first, np.empty(0, np.int64), rng)
        start[r] = s0
        k = 0
        for u in range(n):
            if first[u] >= 0:
                k += 1
                if keep_node:
                    node[r, u] = first[u]
        distinct[r] = k
        total += visits
    return total, final, start, distinct, node


@dataclass
class E3State:
    """Interactive state of one E3 realisation."""

    compiled: Compiled
    x: NDArray[np.float64]
    x0: NDArray[np.float64]
    step: int = 0
    time: float = 0.0
    residual: float = np.inf
    stop_reason: str | None = None
    walker: dict[str, Any] = field(default_factory=dict)


class LinearOperatorEngine:
    """E3.  Executes :class:`LinearRule` specs on static graphs."""

    code = "E3"
    default_max_steps = 10_000  # iterations or walker steps

    def compile(
        self, spec: ModelSpec, graph: StaticGraph, params: dict[str, Any], variant: str | None = None
    ) -> Compiled:
        rule = spec.rule_for(variant)
        if not isinstance(rule, LinearRule):
            raise TypeError(f"E3 cannot execute rule kind {rule.kind!r}")
        data: dict[str, Any] = {"mode": rule.mode}
        if rule.simple_graph:
            require_simple(graph, spec.name)
        if rule.reweight != "none":
            # the walk and the operator are those of a derived weighted graph
            value = float(params[rule.reweight_param]) if rule.reweight_param else None
            graph_used = reweighted(graph, rule.reweight, value)
            data["graph"] = graph_used
        else:
            graph_used = graph
        if rule.nonnegative_weights and graph_used.weights is not None and graph_used.weights.min(initial=0.0) < 0:
            raise ValueError(f"{spec.name}: link weights must not be negative")
        if rule.no_return:
            # the walk never goes back along the link just used; its exact
            # distribution lives on the directed links
            if rule.operator != "T-left" or rule.mode == "flow" or rule.restart:
                raise ValueError(f"{spec.name}: a non-backtracking rule is a plain walk in discrete steps")
            check_no_return(graph_used, spec.name)
            data["no_return"] = True
            if rule.mode == "iterate":
                data["arcs"] = arc_operators(graph_used)
        if rule.coherent:
            if rule.mode != "flow" or graph_used.directed:
                raise ValueError(f"{spec.name}: coherent evolution is a flow on an undirected network")
            data["coherent"] = True
        if rule.mode == "walker":
            if np.any(graph_used.out_degree == 0):
                raise ValueError("random walk undefined: some nodes have no out-edges")
            data["restart"] = float(params[rule.restart]) if rule.restart else 0.0
        else:
            op = rule.operator
            if op == "parameter":
                assert rule.operator_param is not None
                op = _CHOICE[str(params[rule.operator_param])]  # type: ignore[assignment]
            if op == "holdings":
                assert rule.leverage is not None and rule.impact is not None
                data["M"], data["start_map"] = holdings_operator(
                    graph_used, params[rule.leverage], params[rule.impact])
            else:
                data["M"] = build_operator(graph_used, op)
            data["gain"] = _coefficient(rule.gain, params)
            data["source_gain"] = _coefficient(rule.source_gain, params)
            # a flow is dx/dt = -rate * M x; growth reverses the sign
            data["rate"] = (float(params[rule.rate]) if rule.rate else 1.0) * (-1.0 if rule.growth else 1.0)
            data["horizon"] = rule.horizon
            if rule.mode == "flow" and rule.growth and rule.horizon is not None:
                # the largest factor by which the flow can grow up to its horizon:
                # exp(rate * horizon * |M|), with the spectral radius for a
                # symmetric adjacency matrix and the 1-norm otherwise
                size = (metrics.spectral_radius(graph_used)
                        if op == "A-left" and not graph_used.directed
                        else float(abs(data["M"]).sum(axis=0).max()))
                bound = abs(data["rate"]) * rule.horizon * size
                if bound > _MAX_EXPONENT:
                    raise ValueError(
                        f"{spec.name}: values would grow by up to exp({bound:.0f}) and overflow; "
                        "lower the rate")
        return Compiled(spec, graph, params, data, rule)

    @staticmethod
    def _vector(compiled: Compiled, init: InitSpec, seed: int) -> NDArray[np.float64]:
        n = int(compiled.graph.n_nodes)
        gen = np.random.default_rng(int(seed))
        if init.mode == "values":
            if init.values is None or len(init.values) != n:
                raise ValueError("init mode 'values' needs one value per node")
            return np.asarray(init.values, np.float64).copy()
        if init.mode == "random-values":
            return gen.random(n)
        if init.mode == "nodes":
            nodes = check_nodes(init.nodes, n)
        else:
            if init.count > n:
                raise ValueError("more initial nodes than nodes")
            nodes = gen.choice(n, size=init.count, replace=False)
        x = np.zeros(n)
        x[nodes] = 1.0 / nodes.size
        return x

    @staticmethod
    def _start(compiled: Compiled, init: InitSpec) -> int:
        if init.mode == "nodes":
            nodes = check_nodes(init.nodes, compiled.graph.n_nodes)
            if nodes.size != 1:
                raise ValueError("a walker starts from exactly one node")
            return int(nodes[0])
        if init.mode == "random":
            if init.count != 1:
                raise ValueError("a walker starts from exactly one node")
            return -1
        raise ValueError(f"walker mode does not support init mode {init.mode!r}")

    def initialise(self, compiled: Compiled, init: InitSpec, seed: int) -> E3State:
        n = compiled.graph.n_nodes
        if compiled.data["mode"] == "walker":
            rng = seed_state(np.uint64(seed))
            start = self._start(compiled, init)
            if start < 0:
                start = int(randint(rng, n))
            visits = np.zeros(n, np.int64)
            first = np.full(n, -1, np.int64)
            visits[start] = 1
            first[start] = 0
            st = E3State(compiled, np.zeros(0), np.zeros(0))
            st.walker = {"rng": rng, "start": start, "pos": start, "prev": -1, "visits": visits,
                         "first": first, "path": [start]}
            return st
        x0 = self._vector(compiled, init, seed)
        if "start_map" in compiled.data:
            x0 = np.asarray(compiled.data["start_map"] @ x0, np.float64)
        st = E3State(compiled, x0.copy(), x0)
        if compiled.data.get("coherent"):
            if np.count_nonzero(x0) != 1 or float(x0.max()) != 1.0:
                raise ValueError("coherent evolution starts from exactly one node")
            st.walker["psi"] = x0.astype(np.complex128)
        return st

    @staticmethod
    def _flow_end(data: dict[str, Any], stop: StopSpec) -> float:
        """End time of a flow: the run's ``max_time``, else the rule's horizon."""
        if stop.max_time is not None:
            return float(stop.max_time)
        if data.get("horizon") is None:
            raise ValueError("continuous-time linear flow has no end state: give a max_time")
        return float(data["horizon"])

    def _limit(self, stop: StopSpec) -> int:
        return self.default_max_steps if stop.max_steps is None else stop.max_steps

    def advance(self, state: E3State, stop: StopSpec) -> str:
        d = state.compiled.data
        g = d.get("graph", state.compiled.graph)
        mode = d["mode"]
        limit = self._limit(stop)
        if mode == "walker":
            w = state.walker
            empty = np.empty(0, np.float64)
            target = limit if stop.max_time is None else min(limit, int(stop.max_time))
            todo = target - state.step
            if todo > 0:
                path = np.empty(todo, np.int64)
                if d.get("no_return"):
                    pos, prev = walk_no_return(w["pos"], w["prev"], state.step, todo, g.indptr, g.indices,
                                               w["visits"], w["first"], path, w["rng"])
                    w["pos"], w["prev"] = int(pos), int(prev)
                else:
                    w["pos"] = int(_walk(
                        w["pos"], w["start"], state.step, todo, d["restart"], g.indptr, g.indices,
                        g.weights if g.weights is not None else empty, g.weights is not None,
                        w["visits"], w["first"], path, w["rng"],
                    ))
                w["path"].extend(path.tolist())
                state.step = target
            state.time = float(state.step)
            state.stop_reason = "time-limit" if stop.max_time is not None and target < limit else "step-limit"
            return state.stop_reason
        if mode == "flow":
            end = self._flow_end(d, stop)
            dt = end - state.time
            if dt > 0 and d.get("coherent"):
                psi = spla.expm_multiply((-1j * d["rate"] * dt) * d["M"], state.walker["psi"])
                state.walker["psi"] = psi
                state.x = np.abs(psi) ** 2
                state.time = end
            elif dt > 0:
                state.x = spla.expm_multiply((-d["rate"] * dt) * d["M"], state.x)
                state.time = end
            state.stop_reason = "time-limit"
            return state.stop_reason
        why = 2
        target = limit if stop.max_time is None else min(limit, int(stop.max_time))
        if stop.max_time is not None and target < limit:
            why = 1
        while state.step < target:
            if "arcs" in d:
                new, state.residual = arc_iterate(d["arcs"], state.walker, state.x)
            else:
                new = d["gain"] * (d["M"] @ state.x) + d["source_gain"] * state.x0
                state.residual = float(np.abs(new - state.x).sum())
            state.x = new
            state.step += 1
            if state.residual <= TOL * max(1.0, float(np.abs(new).sum())):
                why = 0
                break
        state.time = float(state.step)
        state.stop_reason = STOP_REASONS[why]
        return state.stop_reason

    def finished(self, state: E3State) -> bool:
        return state.stop_reason == "absorbed"

    def observe(self, state: E3State) -> dict[str, Any]:
        if state.compiled.data["mode"] == "walker":
            w = state.walker
            return {"time": state.time, "position": w["pos"], "visits": w["visits"].copy(),
                    "first_visit": w["first"].copy(), "path": np.asarray(w["path"], np.int64)}
        return {"time": state.time, "x": state.x.copy(), "residual": state.residual,
                "n_steps": state.step}

    def trajectory(
        self, state: E3State, stop: StopSpec, n_grid: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], str]:
        """Record the state vector on a grid: every iteration (``iterate``) or
        ``n_grid`` evenly spaced times up to ``max_time`` (``flow``)."""
        d = state.compiled.data
        if d["mode"] == "flow":
            end = self._flow_end(d, stop)
            t = np.linspace(0.0, end, n_grid)
            if d.get("coherent"):
                psi = spla.expm_multiply(-1j * d["rate"] * d["M"], state.walker["psi"], start=0.0,
                                         stop=end, num=n_grid, endpoint=True)
                state.walker["psi"] = np.asarray(psi[-1])
                xs = np.abs(np.asarray(psi)) ** 2
            else:
                xs = spla.expm_multiply(-d["rate"] * d["M"], state.x, start=0.0,
                                        stop=end, num=n_grid, endpoint=True)
            state.x = np.asarray(xs[-1])
            state.time = end
            state.stop_reason = "time-limit"
            return t, np.asarray(xs), state.stop_reason
        rows = [state.x.copy()]
        limit = self._limit(stop)
        if stop.max_time is not None:
            limit = min(limit, int(stop.max_time))
        why = "step-limit"
        while state.step < limit:
            why = self.advance(state, StopSpec(max_steps=state.step + 1))
            rows.append(state.x.copy())
            if why == "absorbed":
                break
        if why != "absorbed" and stop.max_time is not None and limit == int(stop.max_time):
            why = "time-limit"
        state.stop_reason = why
        return np.arange(len(rows), dtype=np.float64), np.asarray(rows), why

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
        d = compiled.data
        g = d.get("graph", compiled.graph)
        seeds = np.asarray(seeds, np.uint64)
        if d["mode"] == "walker":
            limit = self._limit(stop)
            if stop.max_time is not None:
                limit = min(limit, int(stop.max_time))
            empty = np.empty(0, np.float64)
            if d.get("no_return"):
                total, final, start, distinct, most, node = walk_no_return_batch(
                    seeds, g.n_nodes, self._start(compiled, init), limit, g.indptr, g.indices,
                    keep_node_times)
                return BatchOutput(
                    scalars={"final_node": final, "start_node": start, "distinct_nodes": distinct,
                             "max_visits": most},
                    stop_reason=np.full(seeds.size, 2, np.int64),
                    node={"first_visit_step": node} if keep_node_times else None,
                    aggregate={"visit_counts": total},
                )
            total, final, start, distinct, node = _walk_batch(
                seeds, g.n_nodes, self._start(compiled, init), limit, d["restart"],
                g.indptr, g.indices, g.weights if g.weights is not None else empty,
                g.weights is not None, keep_node_times,
            )
            return BatchOutput(
                scalars={"final_node": final, "start_node": start, "distinct_nodes": distinct},
                stop_reason=np.full(seeds.size, 2, np.int64),
                node={"first_visit_step": node} if keep_node_times else None,
                aggregate={"visit_counts": total},
            )
        steps = np.zeros(seeds.size, np.int64)
        resid = np.zeros(seeds.size)
        total_mass = np.zeros(seeds.size)
        reason = np.zeros(seeds.size, np.int64)
        finals = np.zeros((seeds.size, g.n_nodes))
        for r, s in enumerate(seeds):
            st = self.initialise(compiled, init, int(s))
            why = self.advance(st, stop)
            steps[r], resid[r], total_mass[r] = st.step, st.residual, st.x.sum()
            reason[r] = STOP_REASONS.index(why)
            finals[r] = st.x
        scalars: dict[str, NDArray[Any]] = {"sum": total_mass}
        if d["mode"] == "iterate":
            scalars.update(n_steps=steps, residual=resid)
        return BatchOutput(scalars=scalars, stop_reason=reason, node={"final_value": finals})
