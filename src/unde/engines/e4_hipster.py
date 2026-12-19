"""Engine E4, the hipster effect with delayed information (J. D. Touboul,
Discrete Contin. Dyn. Syst. B 24 (2019)).

Executes :class:`~unde.spec.HipsterDelayRule` with no network.  The
delayed differential equation of Section 2.1 for the mean choice z, and
the mean choice of each type, are integrated step by step over a
history buffer: the delayed trend is read at the middle of the step and
held fixed, which leaves the equations linear and solvable exactly, so
the step is second-order accurate.  The delay is rounded to a whole
number of steps, so the delayed value is one the buffer holds.  The history
before the start is the constant z0, as the source's simulations take a
small imbalance as the starting point.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import HipsterDelayRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("q", "beta", "weight", "delay", "z0", "dt")


class HipsterDelayEngine(SteppedEngine):
    """Engine E4 for the hipster model (see the module docstring)."""

    code = "E4"
    default_max_steps = 4000
    substrate_kinds = ("none",)
    time_label = "Time"

    def _values(self, params: dict[str, Any], rule: HipsterDelayRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, HipsterDelayRule)
        v = self._values(params, rule)
        if not 0 <= v["q"] <= 1:
            raise ValueError(f"{spec.id}: the share of anti-conformists must be between 0 and 1")
        if v["beta"] < 0 or v["weight"] < 0 or v["delay"] < 0:
            raise ValueError(f"{spec.id}: the gain, the weight and the delay must not be negative")
        if not 0 < v["dt"] <= 0.1:
            raise ValueError(f"{spec.id}: the step must be positive and no longer than 0.1, since the "
                             "relaxation rate of the equation is 2")
        if abs(v["z0"]) > 1:
            raise ValueError(f"{spec.id}: the starting mean choice must be between -1 and 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, HipsterDelayRule)
        v = self._values(params, rule)
        lag = round(v["delay"] / v["dt"])
        return {**v, "lag": lag, "dt_used": v["delay"] / lag if lag else v["dt"]}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("mean choice z", "mainstream mean choice", "hipster mean choice")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        state.data.update(hist=[c["z0"]] * (c["lag"] + 1), z=c["z0"], rho=np.array([c["z0"], c["z0"]]),
                          peak=0.0, swings=0, last=0.0)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [d["z"], float(d["rho"][0]), float(d["rho"][1])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        h, lag, dt = d["hist"], c["lag"], c["dt_used"]
        # the delayed value at the middle of the step, so the step is second-order accurate
        past = 0.5 * (h[0] + h[1]) if lag >= 1 else d["z"]
        drive = math.tanh(c["beta"] * c["weight"] * past)
        # with the drive held fixed the equations are linear, and this step solves them exactly
        decay = math.exp(-2.0 * dt)
        rest = -(2 * c["q"] - 1) * drive
        z = rest + (d["z"] - rest) * decay
        far = np.array([1.0, -1.0]) * drive  # the rest points of the mainstream and hipster means
        rho = far + (d["rho"] - far) * decay
        if lag:
            h.append(z)
            del h[0]
        else:
            h[0] = z
        d["z"], d["rho"] = z, rho
        d["peak"] = max(d["peak"], abs(z))
        if z * d["last"] < 0 and abs(z) > 1e-6:  # a crossing, ignoring numerical dust
            d["swings"] += 1
        if abs(z) > 1e-6:
            d["last"] = z
        state.time = (state.step + 1) * dt
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        rows = np.asarray([r[0] for r in state.rows], dtype=np.float64)
        late = rows[len(rows) // 2:] if len(rows) > 4 else rows
        return {"final_z": d["z"], "largest_z": d["peak"], "sign_changes": d["swings"],
                "late_amplitude": float(late.max() - late.min()) / 2.0,
                "late_mean_size": float(np.abs(late).mean()),
                "mainstream_z": float(d["rho"][0]), "hipster_z": float(d["rho"][1]),
                "interaction_strength": (2 * c["q"] - 1) * c["beta"] * c["weight"]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
