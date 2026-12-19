"""Engine E4, dynamic Hebbian learning in adaptive frequency oscillators
(L. Righetti, J. Buchli and A. J. Ijspeert, Physica D 216 (2006) 269-281).

Executes :class:`~unde.spec.AdaptiveOscillatorRule` with no network.  The
adaptive Hopf oscillator of Eqs. 36-38, or the adaptive Van der Pol
oscillator of Eqs. 49-51, is integrated with a fixed-step fourth order
Runge-Kutta scheme; the source integrates with an adaptive
Runge-Kutta-Fehlberg(4, 5) scheme instead, so the step is a choice of
this engine.  The oscillator starts on its limit cycle at phase zero,
x = sqrt(mu) and y = 0, as Section 3.1 does.  The frequency of the
oscillations is measured from the upward zero crossings of x over the
last half of the run, so it can be compared with the frequency the
oscillator has learned.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import AdaptiveOscillatorRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("mu", "eps", "omega_init", "base_freq", "amp1", "amp2", "amp3", "amp4", "mean", "alpha", "dt")


class AdaptiveOscillatorEngine(SteppedEngine):
    """Engine E4 for adaptive frequency oscillators (see the module docstring)."""

    code = "E4"
    default_max_steps = 200000
    substrate_kinds = ("none",)
    time_label = "Time (s)"

    def _values(self, params: dict[str, Any], rule: AdaptiveOscillatorRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, AdaptiveOscillatorRule)
        v = self._values(params, rule)
        if v["mu"] <= 0:
            raise ValueError(f"{spec.id}: the amplitude parameter mu must be positive, so that the "
                             "oscillator has a limit cycle")
        if not 0 < v["eps"] < 1:
            raise ValueError(f"{spec.id}: the coupling must lie in (0, 1), as the perturbation series of "
                             "Section 2.2 needs")
        if v["omega_init"] <= 0:
            raise ValueError(f"{spec.id}: the starting frequency must be positive")
        if v["base_freq"] <= 0:
            raise ValueError(f"{spec.id}: the base frequency of the input must be positive")
        if v["alpha"] <= 0:
            raise ValueError(f"{spec.id}: the Van der Pol nonlinearity must be positive")
        if v["dt"] <= 0:
            raise ValueError(f"{spec.id}: the integration step must be positive")
        fastest = v["base_freq"] * max(
            [n for n, k in enumerate(("amp1", "amp2", "amp3", "amp4"), start=1) if v[k] != 0] or [1])
        if v["dt"] * max(fastest, v["omega_init"]) > 0.5:
            raise ValueError(f"{spec.id}: the step must cover the fastest oscillation of the system "
                             "with at least about twelve points")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, AdaptiveOscillatorRule)
        v = self._values(params, rule)
        comps = tuple((v["base_freq"] * n, v[f"amp{n}"]) for n in (1, 2, 3, 4) if v[f"amp{n}"] != 0)
        return {**v, "components": comps, "van_der_pol": rule.van_der_pol}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("x", "y", "frequency omega", "input F")

    def _force(self, c: dict[str, Any], t: float) -> float:
        drive = sum(a * math.sin(f * t) for f, a in c["components"])
        return float(c["mean"]) + float(drive)

    def _rhs(self, c: dict[str, Any], x: float, y: float, w: float,
             t: float) -> tuple[float, float, float]:
        f = self._force(c, t)
        r = math.hypot(x, y)
        learn = (c["eps"] * f * y / r) if r > 0 else 0.0
        if c["van_der_pol"]:  # Eqs. 49-51, whose limit cycle turns the other way
            return (y + c["eps"] * f, -c["alpha"] * (x * x - 1.0) * y - w * w * x, learn)
        return ((c["mu"] - r * r) * x - w * y + c["eps"] * f,
                (c["mu"] - r * r) * y + w * x, -learn)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        state.data.update(x=math.sqrt(c["mu"]), y=0.0, omega=c["omega_init"], t=0.0)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        return [d["x"], d["y"], d["omega"], self._force(c, d["t"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        dt, t = c["dt"], d["t"]
        x, y, w = d["x"], d["y"], d["omega"]
        k1 = self._rhs(c, x, y, w, t)
        k2 = self._rhs(c, x + dt / 2 * k1[0], y + dt / 2 * k1[1], w + dt / 2 * k1[2], t + dt / 2)
        k3 = self._rhs(c, x + dt / 2 * k2[0], y + dt / 2 * k2[1], w + dt / 2 * k2[2], t + dt / 2)
        k4 = self._rhs(c, x + dt * k3[0], y + dt * k3[1], w + dt * k3[2], t + dt)
        d["x"] = x + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        d["y"] = y + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        d["omega"] = w + dt / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        d["t"] = t + dt
        state.time = d["t"]
        if d["omega"] <= 0:  # Section 2.2: a strong zero-frequency component can kill the oscillations
            return "absorbed"
        return None

    def _measured(self, state: SteppedState) -> float:
        """Frequency of the oscillations over the last half of the run, in rad/s."""
        rows = np.asarray([r[0] for r in state.rows], dtype=np.float64)
        if len(rows) < 8:
            return float("nan")
        late = rows[len(rows) // 2:] - rows[len(rows) // 2:].mean()
        up = np.flatnonzero((late[:-1] <= 0) & (late[1:] > 0))
        if len(up) < 2:
            return float("nan")
        # the crossings are placed inside the step by linear interpolation, so that the
        # measured frequency is not limited by the step size
        def crossing(i: int) -> float:
            return float((i + late[i] / (late[i] - late[i + 1]))
                         * state.compiled.data["dt"])
        period = (crossing(int(up[-1])) - crossing(int(up[0]))) / (len(up) - 1)
        return float(2 * math.pi / period)

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        omegas = np.asarray([r[2] for r in state.rows], dtype=np.float64)
        late = omegas[len(omegas) // 2:] if len(omegas) > 4 else omegas
        nearest = min((abs(d["omega"] - f), f) for f, a in c["components"])[1] if c["components"] else 0.0
        return {"final_frequency": d["omega"],
                "late_mean_frequency": float(late.mean()),
                "late_frequency_spread": float(late.max() - late.min()),
                "frequency_change": d["omega"] - c["omega_init"],
                "measured_frequency": self._measured(state),
                "nearest_component": nearest,
                "distance_to_nearest_component": abs(d["omega"] - nearest)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
