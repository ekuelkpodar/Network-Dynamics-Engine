"""Engine E4, quorum sensing in Pseudomonas aeruginosa (J. D. Dockery
and J. P. Keener, Bulletin of Mathematical Biology 63 (2001) 95-116).

Executes :class:`~unde.spec.QuorumSensingRule` with no network.  The
default run is the biofilm of Section 3: a layer of cells of thickness
L, volume fraction ``rho``, holding autoinducer at concentration A,
beside extracellular autoinducer E that diffuses along the layer,

    dA/dt = F(A) + (delta / rho) (E - A),                      (Eq. 23)
    dE/dt = E_xx + (delta / (1 - rho)) (A - E) - k_E E,        (Eq. 24)

with F(A) = V_A A^2 / (K_A + A^2) + A_0 (Eq. 22), no flux at the
substratum and the Robin condition E_x(L) + alpha E(L) = 0 at the top
(Eqs. 25-26).  Both equations are stepped explicitly on a grid of
``cells`` points, with the diffusion taken implicitly (backward Euler) and the exchange
and production terms explicitly, in sub-steps short enough for those.

With ``well_mixed`` set the layer is dropped and the single Eq. 22 is
integrated instead, which is the chemostat case of Section 2.  With
``growing`` set the layer thickens as dL/dt = kappa (L_f - L) (Eq. 45),
on a grid that stretches with it; a ``reset_time`` above zero then also
sheds the layer back to ``reset_thickness`` at that moment, which is the
detachment of Fig. 13.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_banded

from ..analytic_quorum import qs_decay, qs_steady_states
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, QuorumSensingRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("v_a", "k_half", "a0", "delta", "k_e", "k_a", "rho", "thickness", "alpha", "growth_rate",
         "final_thickness", "reset_time", "reset_thickness", "start", "cells", "block")


class QuorumSensingEngine(SteppedEngine):
    """Engine E4 for quorum sensing (see the module docstring)."""

    code = "E4"
    default_max_steps = 2000
    substrate_kinds = ("none",)
    time_label = "Time"

    def _values(self, params: dict[str, Any], rule: QuorumSensingRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, QuorumSensingRule)
        v = self._values(params, rule)
        if not 0 < v["rho"] < 1:
            raise ValueError(f"{spec.id}: the volume fraction of cells must lie strictly between "
                             "zero and one, since both spaces must exist")
        if v["v_a"] <= 0 or v["k_half"] <= 0:
            raise ValueError(f"{spec.id}: the production constants must be positive")
        if v["a0"] < 0 or v["k_a"] < 0 or v["k_e"] < 0:
            raise ValueError(f"{spec.id}: the nominal production and the decay rates must not be "
                             "negative")
        if v["delta"] <= 0:
            raise ValueError(f"{spec.id}: the membrane conductance must be positive")
        if v["thickness"] <= 0 or v["final_thickness"] <= 0 or v["reset_thickness"] <= 0:
            raise ValueError(f"{spec.id}: the thickness of the layer must be positive")
        if v["alpha"] <= 0:
            raise ValueError(f"{spec.id}: the mass transfer coefficient at the top must be positive")
        if v["cells"] < 3 or v["cells"] != int(v["cells"]):
            raise ValueError(f"{spec.id}: the layer needs a whole number of grid points, at least "
                             "three")
        if v["block"] <= 0:
            raise ValueError(f"{spec.id}: the recorded step must be positive")
        if rule.growing and v["growth_rate"] <= 0:
            raise ValueError(f"{spec.id}: a growing colony needs a positive growth rate")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, QuorumSensingRule)
        v = self._values(params, rule)
        n = int(v["cells"])
        decay = qs_decay(v["rho"], v["delta"], v["k_e"], v["k_a"])
        states = qs_steady_states(v["v_a"], v["k_half"], v["a0"], decay)
        return {**v, "n": n, "well_mixed": rule.well_mixed, "growing": rule.growing,
                "decay": decay, "states": states}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        if compiled.data["well_mixed"]:
            return ("autoinducer A", "external autoinducer E", "thickness L")
        return ("autoinducer at the substratum", "external autoinducer at the substratum",
                "mean autoinducer", "thickness L")

    def _production(self, c: dict[str, Any], a: NDArray[np.float64]) -> NDArray[np.float64]:
        """F(A) of Eq. 23: autocatalytic production, the nominal rate, and decay inside the cell."""
        return np.asarray(c["v_a"] * a * a / (c["k_half"] + a * a) + c["a0"] - c["k_a"] * a,
                          dtype=np.float64)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = 1 if c["well_mixed"] else c["n"]
        length = c["thickness"] if not c["growing"] else min(c["thickness"], c["final_thickness"])
        state.data.update(a=np.full(n, c["start"], dtype=np.float64),
                          e=np.full(n, c["start"], dtype=np.float64),
                          length=float(length), t=0.0, reset_done=False)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        if c["well_mixed"]:
            outside = c["delta"] * d["a"][0] / (c["delta"] + c["k_e"] * (1.0 - c["rho"]))
            return [float(d["a"][0]), float(outside), d["length"]]
        return [float(d["a"][0]), float(d["e"][0]), float(d["a"].mean()), d["length"]]

    @staticmethod
    def _diffusion_matrix(n: int, dx: float, alpha: float, dt: float) -> NDArray[np.float64]:
        """Banded matrix of the implicit (backward Euler) step for the diffusion of E.

        The no-flux condition at the substratum and the Robin condition
        at the top (Eqs. 25-26) are written with ghost points, so they
        fold into the first and last rows.
        """
        lam = dt / (dx * dx)
        band = np.zeros((3, n), dtype=np.float64)
        band[0, 1:] = -lam          # upper diagonal
        band[1, :] = 1.0 + 2.0 * lam
        band[2, :-1] = -lam         # lower diagonal
        band[0, 1] = -2.0 * lam     # no flux: the ghost point mirrors its neighbour
        band[2, n - 2] = -2.0 * lam
        band[1, n - 1] += 2.0 * lam * dx * alpha * 0.5 * 2.0
        return band

    def _laplace(self, e: NDArray[np.float64], dx: float, alpha: float) -> NDArray[np.float64]:
        n = len(e)
        padded = np.concatenate(([e[1]], e, [e[n - 2] - 2.0 * dx * alpha * e[n - 1]]))
        return np.asarray((padded[:-2] - 2.0 * e + padded[2:]) / (dx * dx), dtype=np.float64)

    def _substep(self, c: dict[str, Any], d: dict[str, Any], dt: float) -> None:
        a, e = d["a"], d["e"]
        if c["well_mixed"]:
            # d(rho) already holds the decay inside the cell, so only its leak part is added here
            leak = c["decay"] - c["k_a"]
            d["a"] = a + dt * (self._production(c, a) - leak * a)
            d["e"] = d["a"] * c["delta"] / (c["delta"] + c["k_e"] * (1.0 - c["rho"]))
            return
        n, length = c["n"], d["length"]
        dx = length / (n - 1)
        growth = c["growth_rate"] * (c["final_thickness"] - length) if c["growing"] else 0.0
        stretch_a = stretch_e = 0.0
        if growth:
            # the grid stretches with the layer, so in the stretched coordinate the material
            # drifts towards the substratum; the derivative is therefore taken from above
            xi = np.linspace(0.0, 1.0, n)
            speed = xi * growth / length
            forward_a = np.concatenate((np.diff(a), [0.0])) * (n - 1)
            forward_e = np.concatenate((np.diff(e), [0.0])) * (n - 1)
            stretch_a = speed * forward_a
            stretch_e = speed * forward_e
        right = e + dt * (c["delta"] / (1.0 - c["rho"]) * (a - e) - c["k_e"] * e + stretch_e)
        band = self._diffusion_matrix(n, dx, c["alpha"], dt)
        d["e"] = np.asarray(solve_banded((1, 1), band, right), dtype=np.float64)
        d["a"] = a + dt * (self._production(c, a) + c["delta"] / c["rho"] * (e - a) + stretch_a)
        d["length"] = length + dt * growth

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        block = c["block"]
        if c["well_mixed"]:
            fastest = c["decay"] + c["v_a"] / max(c["k_half"], 1e-12)
            dt = min(block, 0.05 / max(fastest, 1e-12))
        else:
            # the diffusion is implicit, so only the exchange and production terms bound the step
            fastest = (c["delta"] / c["rho"] + c["delta"] / (1.0 - c["rho"]) + c["k_e"] + c["k_a"]
                       + c["v_a"] / max(c["k_half"], 1e-12))
            if c["growing"]:  # the stretching of the grid is explicit, so it bounds the step too
                speed = (c["growth_rate"] * abs(c["final_thickness"] - d["length"])
                         / max(d["length"], 1e-12))
                fastest += speed * (c["n"] - 1)
            dt = min(block, 0.05 / max(fastest, 1e-12))
        steps = max(1, int(np.ceil(block / dt)))
        dt = block / steps
        for _ in range(steps):
            self._substep(c, d, dt)
        d["t"] += block
        if (c["growing"] and c["reset_time"] > 0 and not d["reset_done"]
                and d["t"] >= c["reset_time"]):
            # a detachment event: the layer is shed back to a smaller thickness (Fig. 13)
            d["length"] = min(d["length"], c["reset_thickness"])
            d["reset_done"] = True
        state.time = d["t"]
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        a, e = d["a"], d["e"]
        states = c["states"]
        low, high = (states[0], states[-1]) if states else (float("nan"), float("nan"))
        base = float(a[0])
        # the mark of a switched-on colony: above halfway to the high state the well-mixed
        # model has at this density, or halfway between the two states where there are two
        middle = (low + high) / 2 if len(states) == 3 else high / 2
        return {"autoinducer_at_the_substratum": base,
                "external_at_the_substratum": float(e[0]),
                "mean_autoinducer": float(a.mean()),
                "largest_autoinducer": float(a.max()),
                "external_stays_below_internal": bool(np.all(e <= a + 1e-9)),
                "thickness": d["length"],
                "decay_rate": c["decay"],
                "steady_states": len(states),
                "low_state": low,
                "high_state": high,
                "switched_on": bool(base > middle),
                "bistable": len(states) == 3}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"autoinducer": np.asarray(d["a"], dtype=np.float64),
                "external_autoinducer": np.asarray(d["e"], dtype=np.float64)}
