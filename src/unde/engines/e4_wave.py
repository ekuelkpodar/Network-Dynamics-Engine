"""Engine E4, wave equation on a graph: the two wave equations of Friedman and
Tillich (2004), started at rest from given displacements of the nodes.

Executes :class:`~unde.spec.GraphWaveRule` specs on an undirected
:class:`~unde.substrates.static.StaticGraph`.  Link weights, if any, are the
weights a_e of the source's edge measure; every link has length 1.

*Vertex-based equation* (the source's Sec. 4, coefficients alpha = 1,
gamma = c^2, beta = 0).  The displacement is linear along every link, so it is
given by its values on the nodes, and

    d2u_v/dt2 = -c^2 (Delta_V u)(v),   (Delta_V u)(v) = sum_e a_e (u_v - u_w)

over the links e = {v, w} of v (the source's Eq. 2.5 with the counting measure
on the nodes): masses joined by springs.  The solution is u(t) =
cos(c t sqrt(Delta_V)) u(0).  It is integrated as the first-order system
(u, du/dt) with the method and tolerances of the differential-equation engine
(DOP853), over ``OUTPUT_STEPS`` equal intervals of the run.

*Edge-based equation* (alpha = 0, beta = 1, gamma = c^2).  Every link is a
string of length 1, d2u/dt2 = c^2 d2u/dx2 along it; at a node u is continuous
and the slopes of the strings that meet there, weighted by a_e, add up to
zero.  The source's Theorem 4.9: at a node v and a whole number k of time
units (one unit is the time 1/c a wave needs for one link),

    u(v, k) = (T_k(A~) u(., 0))(v),

T_k being the Chebyshev polynomial of the first kind and A~ the adjacency
matrix with every row divided by its sum.  One step of the engine is one time
unit, computed with the recurrence T_(k+1) = 2 x T_k - T_(k-1): u(k + 1) =
2 A~ u(k) - u(k - 1), with u(1) = A~ u(0).  The displacements along the links
between those times are not followed (they depend on the initial shape along
every link, which a network does not carry).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.integrate import solve_ivp

from ..run.config import InitSpec, StopSpec
from ..spec import GraphWaveRule, ModelSpec
from .base import Compiled, check_nodes
from .e4_ode import ATOL, OUTPUT_STEPS, RTOL
from .stepped import SteppedEngine, SteppedState, generator

Vec = NDArray[np.float64]

AT_REST, ABOVE, BELOW = 0, 1, 2
#: most time units one run of the edge-based equation follows (an engineering
#: limit: a run keeps a row of its series for every unit).  A run that gets
#: this far ends with the reason "size-limit".
MOST_UNITS = 1_000_000


def hop_distance(indptr: NDArray[np.int64], indices: NDArray[np.int64], sources: NDArray[np.int64]) -> Vec:
    """Number of links on the shortest way from the nearest of ``sources`` to
    every node (infinite where there is no way)."""
    n = indptr.size - 1
    dist = np.full(n, np.inf)
    dist[sources] = 0.0
    frontier = np.unique(sources)
    d = 0
    while frontier.size:
        d += 1
        near = np.unique(np.concatenate([indices[indptr[u]:indptr[u + 1]] for u in frontier]))
        frontier = near[np.isinf(dist[near])]
        dist[frontier] = d
    return dist


def _wave_rhs(t: float, y: Vec, laplacian: Any, c2: float) -> Vec:
    n = y.size // 2
    return np.concatenate([y[n:], -c2 * (laplacian @ y[:n])])


class GraphWaveEngine(SteppedEngine):
    """Engine E4 for the wave equations on a graph (see the module docstring)."""

    code = "E4"
    default_max_steps = OUTPUT_STEPS
    time_label = "Time"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes", "values")

    def requires_max_time(self, rule: Any) -> bool:
        assert isinstance(rule, GraphWaveRule)
        return rule.form == "vertex"

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, GraphWaveRule)
        c = float(params[rule.speed])
        if not (np.isfinite(c) and c > 0.0):
            raise ValueError(f"{spec.id}: {rule.speed} must be greater than 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, GraphWaveRule)
        n = int(graph.n_nodes)
        if n < 2:
            raise ValueError(f"{spec.id}: the network needs at least two nodes")
        if graph.weights is not None and not (np.all(np.isfinite(graph.weights)) and np.all(graph.weights > 0)):
            raise ValueError(f"{spec.id}: link weights must be greater than 0")
        adjacency = sparse.csr_array(graph.to_scipy(), dtype=np.float64)
        strength = np.asarray(adjacency.sum(axis=1), np.float64).ravel()
        data: dict[str, Any] = {"edge": rule.form == "edge", "c": float(params[rule.speed]), "n": n,
                                "strength": strength, "indptr": np.asarray(graph.indptr, np.int64),
                                "indices": np.asarray(graph.indices, np.int64)}
        if data["edge"]:
            if int(graph.out_degree.min()) < 1:
                raise ValueError(f"{spec.id}: every node needs at least one link")
            data["step_matrix"] = sparse.csr_array(sparse.diags_array(1.0 / strength) @ adjacency)
        else:
            data["laplacian"] = sparse.csr_array(sparse.diags_array(strength) - adjacency)
        return data

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, GraphWaveRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        common = (*self.states(compiled), "largest displacement", "farthest moved node")
        if compiled.data["edge"]:
            return (*common, "weighted sum of displacements")
        return (*common, "sum of displacements", "energy")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = c["n"]
        if init.mode == "values":
            if init.values is None or len(init.values) != n:
                raise ValueError(f"initial displacements need one value per node ({n})")
            u = np.asarray(init.values, np.float64).copy()
            if not np.all(np.isfinite(u)):
                raise ValueError("initial displacements must be finite numbers")
        elif init.mode == "nodes":
            u = np.zeros(n)
            u[check_nodes(init.nodes, n)] = 1.0
        elif init.mode == "random":
            if init.count > n:
                raise ValueError("more initial nodes than nodes in the graph")
            u = np.zeros(n)
            u[generator(state.seed).choice(n, size=init.count, replace=False)] = 1.0
        else:
            raise ValueError(f"init mode {init.mode!r} is not available for this model")
        moved = np.flatnonzero(u != 0.0)
        distance = hop_distance(c["indptr"], c["indices"], moved) if moved.size else np.full(n, np.inf)
        state.data.update(u=u, initial=u.copy(), distance=distance, peak=float(np.abs(u).max()))
        if c["edge"]:
            state.data["previous"] = u.copy()
        else:
            state.data["velocity"] = np.zeros(n)
            state.data["energy0"] = self._energy(state)
            state.data["drift"] = 0.0
        self._codes(state)

    def _codes(self, state: SteppedState) -> None:
        u = state.data["u"]
        state.codes = np.where(u > 0, ABOVE, np.where(u < 0, BELOW, AT_REST)).astype(np.int8)

    def _energy(self, state: SteppedState) -> float:
        """sum_v (du_v/dt)^2 + c^2 sum_e a_e (u_v - u_w)^2 (the source's energy, Sec. 4.1)."""
        c, d = state.compiled.data, state.data
        u, v = d["u"], d["velocity"]
        return float(v @ v + c["c"] ** 2 * (u @ (c["laplacian"] @ u)))

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        u = d["u"]
        counts = np.bincount(state.codes, minlength=3)
        moving = np.flatnonzero(u != 0.0)
        reach = d["distance"][moving]
        reach = reach[np.isfinite(reach)]
        row = [float(counts[0]), float(counts[1]), float(counts[2]), float(np.abs(u).max()),
               float(reach.max()) if reach.size else 0.0]
        if c["edge"]:
            return [*row, float(c["strength"] @ u)]
        return [*row, float(u.sum()), self._energy(state)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if c["edge"]:
            u = d["u"]
            if state.step == 0:
                new = c["step_matrix"] @ u
            else:
                new = 2.0 * (c["step_matrix"] @ u) - d["previous"]
            d["previous"], d["u"] = u, np.asarray(new, np.float64)
            state.time = (state.step + 1) / c["c"]
            why = None
        else:
            if stop.max_time is None:
                raise ValueError("the vertex-based wave equation has no natural end: give a max_time")
            n = c["n"]
            t1 = float(stop.max_time) * (state.step + 1) / OUTPUT_STEPS
            sol = solve_ivp(_wave_rhs, (state.time, t1), np.concatenate([d["u"], d["velocity"]]),
                            method="DOP853", rtol=RTOL, atol=ATOL, args=(c["laplacian"], c["c"] ** 2))
            if not sol.success:
                raise RuntimeError(f"integration failed: {sol.message}")
            d["u"], d["velocity"] = sol.y[:n, -1].copy(), sol.y[n:, -1].copy()
            state.time = t1
            if d["energy0"] > 0:
                d["drift"] = max(d["drift"], abs(self._energy(state) / d["energy0"] - 1.0))
            why = "time-limit" if state.step + 1 >= OUTPUT_STEPS else None
        d["peak"] = max(d["peak"], float(np.abs(d["u"]).max()))
        self._codes(state)
        return why

    def advance(self, state: SteppedState, stop: StopSpec) -> str:
        """As the base class; the edge-based equation has the ceiling :data:`MOST_UNITS`."""
        if not state.compiled.data["edge"]:
            return super().advance(state, stop)
        limit = self.default_max_steps if stop.max_steps is None else int(stop.max_steps)
        why = super().advance(state, stop.model_copy(update={"max_steps": min(limit, MOST_UNITS)}))
        if why == "step-limit" and state.step >= MOST_UNITS:
            state.stop_reason = why = "size-limit"
        return why

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return 1

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        row = self._row(state)
        out: dict[str, Any] = {"n_nodes": c["n"], "duration": float(state.time),
                               "final_largest_displacement": row[3], "largest_displacement": d["peak"],
                               "farthest_moved_node": row[4], "nodes_moved": int(row[1] + row[2])}
        if c["edge"]:
            out["weighted_sum"] = row[5]
        else:
            out.update(sum_of_displacements=row[5], energy=row[6], largest_energy_drift=d["drift"])
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        assert state.codes is not None
        out = {"final_state": state.codes.copy(), "displacement": d["u"].copy(),
               "initial_displacement": d["initial"].copy(), "distance_from_start": d["distance"].copy()}
        if "velocity" in d:
            out["velocity"] = d["velocity"].copy()
        return out
