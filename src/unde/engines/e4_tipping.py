"""Engine E4 for cascades among coupled bistable elements.

Executes :class:`~unde.spec.TippingCascadeRule` specs.  Every node i of a
static network carries a real state x_i that follows

    dx_i/dt = -a (x_i - x0)^3 + b (x_i - x0) + r_i + d sum_j A_ij x_j,

where A_ij = 1 when there is a link from node j to node i (on an undirected
network every link acts in both directions).  Alone and with r = 0 an element
rests at x0 - sqrt(b/a) or at x0 + sqrt(b/a); raising r past
r_crit = (2 b / 3) sqrt(b / (3 a)) removes the lower resting state and the
element tips to the upper one.

A run is one cascade experiment in the sense of Kroenke et al. (2020),
Sec. II C.  All elements start in the lower resting state with every r_i = 0.
Then, repeatedly: the control parameter of the start node is raised by
``ramp_step``; the equations are integrated until the system is at rest
(largest |dx_i/dt| below ``rest_speed``); if at rest an element has tipped
(x_i > x0) the run ends, otherwise the control parameter is raised again.

One step of the engine integrates the equations over ``check_interval`` units
of time (SciPy's DOP853, tight tolerances) and then tests for rest, so the rest
condition is tested on a grid of times and the time series has one row per
interval.  The run is deterministic once the start node is chosen.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, TippingCascadeRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

RTOL, ATOL = 1e-9, 1e-12

Vec = NDArray[np.float64]


def reachable_from(indptr: NDArray[np.int64], indices: NDArray[np.int32], start: int) -> NDArray[np.bool_]:
    """Nodes that can be reached from ``start`` along the links (``start`` included)."""
    seen = np.zeros(indptr.size - 1, np.bool_)
    seen[start] = True
    stack = [start]
    while stack:
        u = stack.pop()
        for v in indices[indptr[u]:indptr[u + 1]]:
            if not seen[v]:
                seen[v] = True
                stack.append(int(v))
    return seen


class TippingCascadeEngine(SteppedEngine):
    """Engine E4 for :class:`~unde.spec.TippingCascadeRule`."""

    code = "E4"
    default_max_steps = 100_000
    time_label = "Time"
    substrate_kinds = ("static",)
    allow_directed = True
    init_modes = ("random", "nodes")
    single_start = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, TippingCascadeRule)
        for name in (rule.cubic, rule.linear, rule.ramp_step, rule.rest_speed, rule.check_interval):
            if not float(params[name]) > 0.0:
                raise ValueError(f"{spec.id}: {name} must be positive")
        if float(params[rule.coupling]) < 0.0:
            raise ValueError(f"{spec.id}: {rule.coupling} must not be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, TippingCascadeRule)
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: every link has the same coupling strength; "
                             "the network must not carry weights")
        a, b = float(params[rule.cubic]), float(params[rule.linear])
        # row i of the transpose lists the nodes j with a link j -> i
        return {"a": a, "b": b, "x0": float(params[rule.midpoint]), "d": float(params[rule.coupling]),
                "dr": float(params[rule.ramp_step]), "eps": float(params[rule.rest_speed]),
                "dt": float(params[rule.check_interval]), "drive": graph.to_scipy().T.tocsr()}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("not tipped", "tipped")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*self.states(compiled), "control parameter")

    @staticmethod
    def _rhs(t: float, x: Vec, c: dict[str, Any], r: Vec) -> Vec:
        y = x - c["x0"]
        return np.asarray(-c["a"] * y ** 3 + c["b"] * y + r + c["d"] * (c["drive"] @ x))

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled
        g = c.graph
        n = g.n_nodes
        if init.mode == "random" and init.count != 1:
            raise ValueError("a cascade starts from one node: use a count of 1")
        start = choose_nodes(init, n, generator(state.seed))
        if start.size != 1:
            raise ValueError("a cascade starts from one node: list exactly one")
        m = int(start[0])
        d = c.data
        state.codes = np.zeros(n, np.int8)
        state.data.update(x=np.full(n, d["x0"] - math.sqrt(d["b"] / d["a"])), r=np.zeros(n), start=m,
                          at_rest=True, tipped_at=np.full(n, np.nan),
                          reachable=reachable_from(g.indptr, g.indices, m))

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        n_tipped = int(np.count_nonzero(state.codes))
        return [float(state.codes.size - n_tipped), float(n_tipped),
                float(state.data["r"][state.data["start"]])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, s = state.compiled.data, state.data
        if s["at_rest"]:
            s["r"][s["start"]] += c["dr"]
        sol = solve_ivp(self._rhs, (0.0, c["dt"]), s["x"], method="DOP853", rtol=RTOL, atol=ATOL,
                        args=(c, s["r"]))
        if not sol.success:
            raise RuntimeError(f"integration failed: {sol.message}")
        x = s["x"] = sol.y[:, -1]
        state.time += c["dt"]
        tipped = x > c["x0"]
        assert state.codes is not None
        s["tipped_at"][tipped & (state.codes == 0)] = state.time
        state.codes[:] = tipped
        s["at_rest"] = bool(np.abs(self._rhs(0.0, x, c, s["r"])).max() < c["eps"])
        return "absorbed" if s["at_rest"] and bool(tipped.any()) else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        s = state.data
        assert state.codes is not None
        m = s["start"]
        others = np.ones(state.codes.size, np.bool_)
        others[m] = False
        n_reachable = int(np.count_nonzero(s["reachable"] & others))
        n_others = int(np.count_nonzero((state.codes == 1) & others))
        return {"cascade_size": n_others / n_reachable if n_reachable else 0.0,
                "n_tipped": int(np.count_nonzero(state.codes)), "n_tipped_others": n_others,
                "n_reachable": n_reachable, "start_node": m, "control_parameter": float(s["r"][m]),
                "duration": state.time}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        s = state.data
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "x": s["x"].copy(), "tipped_at": s["tipped_at"].copy(),
                "reachable": s["reachable"].astype(np.int8)}
