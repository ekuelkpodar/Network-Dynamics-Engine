"""Engine E4: ordinary differential equations.

Executes :class:`~unde.spec.OdeRule` specs.  A run needs an end time; it is
divided into ``OUTPUT_STEPS`` equal intervals and each is integrated with
SciPy's DOP853 (explicit Runge-Kutta of order 8, adaptive step) to tight
tolerances, so the recorded values are accurate independently of the output
spacing.  The models are deterministic: every realisation is identical.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, OdeRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

OUTPUT_STEPS = 200
RTOL, ATOL = 1e-10, 1e-13

Rhs = Callable[[float, NDArray[np.float64], dict[str, Any]], NDArray[np.float64]]


def _bass(t: float, y: NDArray[np.float64], p: dict[str, Any]) -> NDArray[np.float64]:
    return np.array([(p["p"] + p["q"] * y[0]) * (1.0 - y[0])])


def _bass_series(y: NDArray[np.float64], p: dict[str, Any]) -> list[float]:
    f = float(y[0])
    return [f, p["m"] * f, p["m"] * (p["p"] + p["q"] * f) * (1.0 - f)]


#: system name -> (right-hand side, initial state, series names, series values)
SYSTEMS: dict[str, tuple[Rhs, Callable[[dict[str, Any]], NDArray[np.float64]], tuple[str, ...],
                         Callable[[NDArray[np.float64], dict[str, Any]], list[float]]]] = {
    "bass": (_bass, lambda p: np.zeros(1), ("F", "adopters", "sales"), _bass_series),
}


class OdeEngine(SteppedEngine):
    """Engine E4."""

    code = "E4"
    default_max_steps = OUTPUT_STEPS
    time_label = "Time"
    substrate_kinds = ("none",)
    needs_max_time = True

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, OdeRule)
        return {"system": rule.system}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return SYSTEMS[compiled.data["system"]][2]

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled
        state.data["y"] = SYSTEMS[c.data["system"]][1](c.params)

    def _row(self, state: SteppedState) -> list[float]:
        c = state.compiled
        return SYSTEMS[c.data["system"]][3](state.data["y"], c.params)

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        if stop.max_time is None:
            raise ValueError("a differential-equation model has no natural end: give a max_time")
        c = state.compiled
        rhs = SYSTEMS[c.data["system"]][0]
        t1 = float(stop.max_time) * (state.step + 1) / OUTPUT_STEPS
        sol = solve_ivp(rhs, (state.time, t1), state.data["y"], method="DOP853", rtol=RTOL,
                        atol=ATOL, args=(c.params,))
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
        if state.compiled.data["system"] == "bass":
            k = int(np.argmax(arr[:, 2]))
            out.update(peak_sales=float(arr[k, 2]), peak_sales_time=float(state.times[k]))
        return out
