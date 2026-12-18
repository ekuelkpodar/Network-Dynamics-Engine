"""Engine E3, geomorphologic instantaneous unit hydrograph (I. Rodriguez-
Iturbe and J. B. Valdes, Water Resources Research 15 (1979)).

Executes :class:`~unde.spec.GeomorphologicIUHRule` with no network.  The
state probabilities theta(t) over orders 1, 2, 3a, 3b and the outlet start
at theta(0) of Eqs. (24)-(26) and move by theta <- theta exp(A dt) with A of
Eq. (30); the IUH is the outflow 2 lambda_3 theta_3b (Eq. 31).  It stops
when all but 1e-6 of the rain has left the basin.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from ..analytic_giuh import (
    giuh_generator,
    giuh_initial,
    giuh_peak,
    giuh_peak_regression,
    giuh_transitions,
)
from ..run.config import InitSpec, StopSpec
from ..spec import GeomorphologicIUHRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

LEFT = 1e-6


class GeomorphologicIUHEngine(SteppedEngine):
    """Engine E3 for the geomorphologic IUH (see the module docstring)."""

    code = "E3"
    default_max_steps = 100_000
    substrate_kinds = ("none",)
    time_label = "Time (hours)"

    def _values(self, params: dict[str, Any], rule: GeomorphologicIUHRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in
                ("rb", "ra", "rl", "length", "velocity", "dt")}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, GeomorphologicIUHRule)
        v = self._values(params, rule)
        if v["rb"] <= 2 or v["rl"] <= 1:
            raise ValueError(f"{spec.id}: R_B must exceed 2 and R_L exceed 1")
        if min(v["length"], v["velocity"], v["dt"]) <= 0:
            raise ValueError(f"{spec.id}: the length, the velocity and dt must be positive")
        th = giuh_initial(v["rb"], v["ra"])
        if th.min() < 0:
            raise ValueError(f"{spec.id}: these Horton ratios give a negative initial probability "
                             "(the source needs R_A well above R_B)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, GeomorphologicIUHRule)
        v = self._values(params, rule)
        a = giuh_generator(v["rb"], v["rl"], v["length"], v["velocity"])
        return {**v, "A": a, "step": expm(a * v["dt"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("IUH (per hour)", "share of the rain at the outlet", "share in first-order streams",
                "share in second-order streams", "share in the third-order stream")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        th = np.concatenate([giuh_initial(c["rb"], c["ra"]), [0.0, 0.0]])
        state.data.update(theta=th, theta0=th.copy())

    def _row(self, state: SteppedState) -> list[float]:
        th, a = state.data["theta"], state.compiled.data["A"]
        return [float(a[3, 4] * th[3]), float(th[4]), float(th[0]), float(th[1]), float(th[2] + th[3])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        d["theta"] = d["theta"] @ c["step"]
        state.time = c["dt"] * (state.step + 1)
        return "absorbed" if d["theta"][4] >= 1.0 - LEFT else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        args = (c["rb"], c["ra"], c["rl"], c["length"], c["velocity"])
        qp, tp = giuh_peak(*args)
        qr, tr = giuh_peak_regression(*args)
        p12, p13 = giuh_transitions(c["rb"])
        th0 = d["theta0"]
        return {"peak": qp, "time_to_peak": tp, "peak_eq44": qr, "time_to_peak_eq45": tr,
                "IR": qp * tp, "IR_formula": 0.58 * (c["rb"] / c["ra"]) ** 0.55 * c["rl"] ** 0.05,
                "theta1_0": float(th0[0]), "theta2_0": float(th0[1]), "theta3_0": float(th0[2]),
                "p12": p12, "p13": p13, "at_outlet": float(d["theta"][4])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
