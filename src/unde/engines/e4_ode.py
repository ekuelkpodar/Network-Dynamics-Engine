"""Engine E4: ordinary differential equations.

Executes :class:`~unde.spec.OdeRule` specs.  A run needs an end time; it is
divided into ``OUTPUT_STEPS`` equal intervals and each is integrated with
SciPy's DOP853 (explicit Runge-Kutta of order 8, adaptive step) to tight
tolerances, so the recorded values are accurate independently of the output
spacing.

A system either has no network (``bass``: one equation, deterministic, every
realisation identical) or lives on the nodes of a static graph (``kuramoto``:
one phase per node).  For a system on a graph the equations themselves are
deterministic; what differs between realisations is the draw of the natural
frequencies and of the initial phases.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, OdeRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

OUTPUT_STEPS = 200
RTOL, ATOL = 1e-10, 1e-13

Vec = NDArray[np.float64]


@dataclass(frozen=True)
class OdeSystem:
    """A right-hand side and what is recorded of its solution.

    ``ctx`` is what the functions receive besides the state: the parameters for
    a system without a network, and for a system on a graph the dictionary
    built by ``prepare`` (per graph) and completed by ``begin`` (per realisation).
    """

    substrate: str
    rhs: Callable[[float, Vec, dict[str, Any]], Vec]
    series_names: tuple[str, ...]
    series: Callable[[Vec, dict[str, Any]], list[float]]
    #: per realisation: returns (context, initial state)
    begin: Callable[[dict[str, Any], InitSpec, int], tuple[dict[str, Any], Vec]]
    #: per compile: checks the graph and parameters, returns the shared context
    prepare: Callable[[ModelSpec, Any, dict[str, Any]], dict[str, Any]] = lambda spec, graph, p: p


# ----------------------------------------------------------------- Bass
def _bass(t: float, y: Vec, p: dict[str, Any]) -> Vec:
    return np.array([(p["p"] + p["q"] * y[0]) * (1.0 - y[0])])


def _bass_series(y: Vec, p: dict[str, Any]) -> list[float]:
    f = float(y[0])
    return [f, p["m"] * f, p["m"] * (p["p"] + p["q"] * f) * (1.0 - f)]


# ------------------------------------------------------------- Kuramoto
def _kuramoto_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    n = graph.n_nodes
    if n < 2:
        raise ValueError(f"{spec.id}: needs a network with at least two nodes")
    omega = np.asarray(p["omega"], np.float64)
    if omega.ndim == 1 and omega.size != n:
        raise ValueError(f"{spec.id}: omega needs one value per node ({n}), got {omega.size}")
    scale = {"none": 1.0, "size": 1.0 / n, "mean-degree": n / max(2.0 * graph.n_edges, 1.0)}
    # all pairs linked with weight 1: the sum over neighbours is a sum over everyone
    complete = graph.weights is None and graph.n_edges == n * (n - 1) // 2
    return {"n": n, "k": float(p["coupling"]) * scale[p["normalisation"]], "complete": complete,
            "adjacency": None if complete else graph.to_scipy(), "frequencies": p["frequencies"],
            "width": float(p["frequency_width"]), "given": np.broadcast_to(omega, (n,))}


def _kuramoto_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """Draw the natural frequencies, then the initial phases, from the realisation's stream."""
    rng = generator(seed)
    n, kind, width = shared["n"], shared["frequencies"], shared["width"]
    if kind == "given":
        omega = np.array(shared["given"], np.float64)
    elif kind == "lorentzian":
        omega = width * rng.standard_cauchy(n)
    elif kind == "gaussian":
        omega = rng.normal(0.0, width, n) if width > 0 else np.zeros(n)
    else:
        omega = rng.uniform(-width, width, n)
    if init.mode == "values":
        if init.values is None or len(init.values) != n:
            raise ValueError(f"initial phases need one value per node ({n})")
        theta = np.asarray(init.values, np.float64)
    elif init.mode == "random":
        theta = rng.uniform(-np.pi, np.pi, n)
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    return {**shared, "omega": omega, "theta0": theta.copy()}, theta


def _kuramoto(t: float, theta: Vec, c: dict[str, Any]) -> Vec:
    """omega_i + k sum_j A_ij sin(theta_j - theta_i), with the sine of the
    difference expanded so that the sum is two matrix-vector products."""
    s, co = np.sin(theta), np.cos(theta)
    if c["complete"]:
        # the j = i terms cancel: cos_i sin_i - sin_i cos_i = 0
        pull = co * s.sum() - s * co.sum()
    else:
        a = c["adjacency"]
        pull = co * (a @ s) - s * (a @ co)
    return np.asarray(c["omega"] + c["k"] * pull)


def kuramoto_order(theta: Vec) -> float:
    """r = |mean_j exp(i theta_j)|."""
    return float(np.hypot(np.cos(theta).mean(), np.sin(theta).mean()))


#: system name -> definition
SYSTEMS: dict[str, OdeSystem] = {
    "bass": OdeSystem("none", _bass, ("F", "adopters", "sales"), _bass_series,
                      lambda p, init, seed: (p, np.zeros(1))),
    "kuramoto": OdeSystem("static", _kuramoto, ("r",), lambda y, c: [kuramoto_order(y)],
                          _kuramoto_begin, _kuramoto_prepare),
}


class OdeEngine(SteppedEngine):
    """Engine E4."""

    code = "E4"
    default_max_steps = OUTPUT_STEPS
    time_label = "Time"
    substrate_kinds = ("none", "static")
    needs_max_time = True

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, OdeRule)
        system = SYSTEMS[rule.system]
        if graph.kind != system.substrate:
            raise ValueError(f"{spec.id}: the {rule.system} system does not run on {graph.kind} substrates")
        return {"system": rule.system, "shared": system.prepare(spec, graph, params)}

    def _system(self, compiled: Compiled) -> OdeSystem:
        return SYSTEMS[compiled.data["system"]]

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return self._system(compiled).series_names

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled
        state.data["ctx"], state.data["y"] = self._system(c).begin(c.data["shared"], init, state.seed)

    def _row(self, state: SteppedState) -> list[float]:
        return self._system(state.compiled).series(state.data["y"], state.data["ctx"])

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        if stop.max_time is None:
            raise ValueError("a differential-equation model has no natural end: give a max_time")
        rhs = self._system(state.compiled).rhs
        t1 = float(stop.max_time) * (state.step + 1) / OUTPUT_STEPS
        sol = solve_ivp(rhs, (state.time, t1), state.data["y"], method="DOP853", rtol=RTOL,
                        atol=ATOL, args=(state.data["ctx"],))
        if not sol.success:
            raise RuntimeError(f"integration failed: {sol.message}")
        state.data["y"] = sol.y[:, -1]
        state.time = t1
        return "time-limit" if state.step + 1 >= OUTPUT_STEPS else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        names = self.series_names(state.compiled)
        arr = np.asarray(state.rows, np.float64)
        out: dict[str, Any] = {"duration": state.time}
        for i, name in enumerate(names):
            out[f"final_{name}"] = float(arr[-1, i])
        system = state.compiled.data["system"]
        if system == "bass":
            k = int(np.argmax(arr[:, 2]))
            out.update(peak_sales=float(arr[k, 2]), peak_sales_time=float(state.times[k]))
        if system == "kuramoto":
            # average over the second half of what has been recorded so far
            out["late_mean_r"] = float(arr[arr.shape[0] // 2:, 0].mean())
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        if state.compiled.data["system"] != "kuramoto":
            return {}
        ctx, theta = state.data["ctx"], state.data["y"]
        elapsed = state.time
        rate = (theta - ctx["theta0"]) / elapsed if elapsed > 0 else np.zeros_like(theta)
        return {"phase": np.angle(np.exp(1j * theta)), "natural_frequency": ctx["omega"].copy(),
                "mean_frequency": rate}
