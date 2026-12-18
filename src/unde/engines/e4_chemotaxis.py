"""Engine E4, slime-mould aggregation as an instability (E. F. Keller and
L. A. Segel, J. Theor. Biol. 26 (1970)).

Executes :class:`~unde.spec.ChemotaxisAggregationRule` with no network.
The simplified model (Eqs. 3.4-3.5) is solved on a ring (a line with
periodic ends) cut into equal cells: acrasin rho by central differences,
the amoeba density a in conservative form with the flux
-D2 da/dx + delta a d(ln rho)/dx at each face, the drift term taken
upwind so that a stays positive.  Time steps are explicit Euler, with
sub-steps short enough for diffusion and drift.  The source gives no
parameter values and does no simulation; it derives the dispersion
relation (Eq. 4.11) and the onset condition (Eq. 4.13), which the
results report for the longest wave the ring holds.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_chemotaxis import (
    keller_segel_equilibrium,
    keller_segel_growth_rate,
    keller_segel_kbar,
    keller_segel_unstable,
)
from ..run.config import InitSpec, StopSpec
from ..spec import ChemotaxisAggregationRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("a0", "delta", "d2", "d_rho", "k_max", "k_sat", "f0", "f1", "length", "cells", "eps", "mode", "dt")
PHYS = ("delta", "d2", "d_rho", "k_max", "k_sat", "f0", "f1")


class ChemotaxisEngine(SteppedEngine):
    """Engine E4 for the Keller-Segel model (see the module docstring)."""

    code = "E4"
    default_max_steps = 200
    substrate_kinds = ("none",)
    time_label = "Time"

    def _values(self, params: dict[str, Any], rule: ChemotaxisAggregationRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ChemotaxisAggregationRule)
        v = self._values(params, rule)
        if min(v["a0"], v["d2"], v["d_rho"], v["k_max"], v["f0"], v["length"], v["dt"]) <= 0:
            raise ValueError(f"{spec.id}: a0, D2, D_rho, k_max, f0, the length and the step must be positive")
        if min(v["delta"], v["k_sat"], v["f1"], v["eps"]) < 0 or v["eps"] >= 0.5:
            raise ValueError(f"{spec.id}: delta, K and f1 must not be negative and 0 <= eps < 0.5")
        if v["cells"] != int(v["cells"]) or not 8 <= v["cells"] <= 4096:
            raise ValueError(f"{spec.id}: the ring needs a whole number of cells from 8 to 4096")
        if v["mode"] != int(v["mode"]) or not 0 <= v["mode"] < v["cells"] / 2:
            raise ValueError(f"{spec.id}: the mode must be a whole number from 0 to half the cells")
        rho0 = keller_segel_equilibrium(v["a0"], v["k_max"], v["k_sat"], v["f0"], v["f1"])
        if v["f1"] * v["a0"] >= keller_segel_kbar(rho0, v["k_max"], v["k_sat"]):
            raise ValueError(f"{spec.id}: a0 f'(rho0) >= k_bar, so the acrasin level itself runs away "
                             "(the uniform state is unstable without any amoeba movement)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ChemotaxisAggregationRule)
        v = self._values(params, rule)
        rho0 = keller_segel_equilibrium(v["a0"], v["k_max"], v["k_sat"], v["f0"], v["f1"])
        n = int(v["cells"])
        return {**v, "n": n, "dx": v["length"] / n, "rho0": rho0}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("amoebae max / mean", "acrasin max / mean", "longest-wave amplitude")

    def _sigma(self, c: dict[str, Any], m: int) -> float:
        q = 2 * math.pi * m / c["length"]
        return keller_segel_growth_rate(q, a0=c["a0"], rho0=c["rho0"], **{k: c[k] for k in PHYS})

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n, a0, rho0, eps = c["n"], c["a0"], c["rho0"], c["eps"]
        x = (np.arange(n) + 0.5) * c["dx"]
        m = int(c["mode"])
        if m == 0:
            z = generator(state.seed).standard_normal(n)
            z -= z.mean()
            a = a0 * (1 + eps * z / max(1.0, float(np.abs(z).max())))
            rho = np.full(n, rho0)
        else:  # the growing eigenmode, from Eq. 4.9b: a_hat = D1 q^2 rho_hat / (D2 q^2 + sigma)
            q = 2 * math.pi * m / c["length"]
            s = self._sigma(c, m)
            d1 = c["delta"] * a0 / rho0
            ratio = d1 * q * q / (c["d2"] * q * q + s)
            r_hat = eps * rho0 * min(1.0, a0 / (ratio * rho0))
            rho = rho0 + r_hat * np.cos(q * x)
            a = a0 + ratio * r_hat * np.cos(q * x)
        state.data.update(a=a, rho=rho, x=x, peak=0.0)

    def _amp(self, c: dict[str, Any], a: NDArray[np.float64]) -> float:
        return float(2 * abs(np.fft.rfft(a)[1]) / c["n"] / c["a0"])

    def _row(self, state: SteppedState) -> list[float]:
        c, a, rho = state.compiled.data, state.data["a"], state.data["rho"]
        return [float(a.max() / a.mean()), float(rho.max() / rho.mean()), self._amp(c, a)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        a, rho = d["a"], d["rho"]
        dx, d2, drho, delta = c["dx"], c["d2"], c["d_rho"], c["delta"]
        left = c["dt"]
        while left > 0:
            u = delta * (np.roll(np.log(rho), -1) - np.log(rho)) / dx  # drift at face i+1/2
            h = min(left, 0.2 * dx * dx / max(d2, drho), 0.4 * dx / max(float(np.abs(u).max()), 1e-300))
            up = np.where(u > 0, a, np.roll(a, -1))
            flux = -d2 * (np.roll(a, -1) - a) / dx + u * up
            lap = (np.roll(rho, -1) - 2 * rho + np.roll(rho, 1)) / (dx * dx)
            react = -c["k_max"] / (1 + c["k_sat"] * rho) * rho + a * (c["f0"] + c["f1"] * rho)
            a = a - h * (flux - np.roll(flux, 1)) / dx
            rho = rho + h * (react + drho * lap)
            left -= h
        d["a"], d["rho"] = a, rho
        d["peak"] = max(d["peak"], float(a.max() / a.mean()))
        state.time = (state.step + 1) * c["dt"]
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c = state.compiled.data
        q1 = 2 * math.pi / c["length"]
        rates = [self._sigma(c, m) for m in range(1, c["n"] // 2)]
        return {
            "rho0": c["rho0"],
            "kbar": keller_segel_kbar(c["rho0"], c["k_max"], c["k_sat"]),
            "longest_wave_growth_rate": rates[0],
            "fastest_wave_count": int(np.argmax(rates)) + 1,
            "fastest_growth_rate": float(max(rates)),
            "unstable": keller_segel_unstable(q1, a0=c["a0"], rho0=c["rho0"], **{k: c[k] for k in PHYS}),
            "amoeba_total": float(state.data["a"].sum() * c["dx"]),
            "peak_amoeba_ratio": state.data["peak"],
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
