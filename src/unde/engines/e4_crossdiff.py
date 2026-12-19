"""Engine E4, spatial segregation by cross-diffusion (N. Shigesada,
K. Kawasaki and E. Teramoto, J. Theor. Biol. 79 (1979)).

Executes :class:`~unde.spec.CrossDiffusionRule` with no network.  The
habitat [0, L] is cut into equal cells.  The flow of species i across
each inner face is Eq. 17 in finite differences,

    J_i = -(phi_i(right) - phi_i(left)) / dx - gamma_i n_i(face) U'(face),
    phi_i = (alpha_i + beta_i1 n1 + beta_i2 n2) n_i,

with n_i(face) the mean of the two cells, and J_i = 0 at both ends.  With
``competition`` the growth terms of Eq. 26 are added.  The equations are
stiff (the cross-diffusion coefficient beta21 n1 can be large), so each
output step is integrated with an implicit BDF method using the banded
sparsity of the Jacobian.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from ..run.config import InitSpec, StopSpec
from ..spec import CrossDiffusionRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("alpha1", "alpha2", "beta11", "beta12", "beta21", "beta22", "gamma1", "gamma2", "u_curv", "u_min",
         "length", "n1", "n2", "eps1", "eps2", "mu11", "mu12", "mu21", "mu22", "cells", "dt")
Arr = NDArray[np.float64]


def crossdiff_rhs(y: Arr, c: dict[str, Any]) -> Arr:
    """Time derivative of the stacked densities (n1 per cell, then n2 per cell)."""
    n, dx, uf = c["n"], c["dx"], c["uf"]
    n1, n2 = y[:n], y[n:]
    out = np.empty_like(y)
    for k, (ni, a, b1, b2, g) in enumerate(((n1, c["alpha1"], c["beta11"], c["beta12"], c["gamma1"]),
                                             (n2, c["alpha2"], c["beta21"], c["beta22"], c["gamma2"]))):
        phi = (a + b1 * n1 + b2 * n2) * ni
        j = np.zeros(n + 1)
        j[1:-1] = -(phi[1:] - phi[:-1]) / dx - g * uf * 0.5 * (ni[1:] + ni[:-1])
        out[k * n:(k + 1) * n] = -(j[1:] - j[:-1]) / dx
    if c["competition"]:
        out[:n] += (c["eps1"] - c["mu11"] * n1 - c["mu12"] * n2) * n1
        out[n:] += (c["eps2"] - c["mu21"] * n1 - c["mu22"] * n2) * n2
    return out


class CrossDiffusionEngine(SteppedEngine):
    """Engine E4 for the Shigesada-Kawasaki-Teramoto model (see the module docstring)."""

    code = "E4"
    default_max_steps = 100
    substrate_kinds = ("none",)
    time_label = "Time"

    def _values(self, params: dict[str, Any], rule: CrossDiffusionRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, CrossDiffusionRule)
        v = self._values(params, rule)
        if min(v["alpha1"], v["alpha2"], v["length"], v["dt"]) <= 0:
            raise ValueError(f"{spec.id}: alpha1, alpha2, the length and the step must be positive")
        if min(v[k] for k in NAMES if k.startswith(("beta", "gamma", "eps", "mu")) or k in ("n1", "n2")) < 0:
            raise ValueError(f"{spec.id}: the beta, gamma, eps and mu coefficients and the totals must not "
                             "be negative")
        if v["n1"] + v["n2"] <= 0:
            raise ValueError(f"{spec.id}: at least one species needs individuals")
        if v["cells"] != int(v["cells"]) or not 10 <= v["cells"] <= 2000:
            raise ValueError(f"{spec.id}: the habitat needs a whole number of cells from 10 to 2000")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, CrossDiffusionRule)
        v = self._values(params, rule)
        n = int(v["cells"])
        dx = v["length"] / n
        x = (np.arange(n) + 0.5) * dx
        uf = 2 * v["u_curv"] * (np.arange(1, n) * dx - v["u_min"])  # U'(x) at the inner faces
        band = np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
        sparsity = np.kron(np.ones((2, 2)), band)
        return {**v, "n": n, "dx": dx, "x": x, "uf": uf, "sparsity": sparsity, "competition": rule.competition}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("species 1 total", "species 2 total", "species 1 peak position", "species 2 peak position",
                "overlap")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = c["n"]
        state.data["y"] = np.concatenate((np.full(n, c["n1"] / c["length"]), np.full(n, c["n2"] / c["length"])))

    def _parts(self, state: SteppedState) -> tuple[Arr, Arr]:
        n, y = state.compiled.data["n"], state.data["y"]
        return y[:n], y[n:]

    def _row(self, state: SteppedState) -> list[float]:
        c = state.compiled.data
        n1, n2 = self._parts(state)
        t1, t2 = float(n1.sum() * c["dx"]), float(n2.sum() * c["dx"])
        overlap = float(np.minimum(n1, n2).sum() * c["dx"] / min(t1, t2)) if min(t1, t2) > 1e-12 else 0.0
        return [t1, t2, float(c["x"][int(np.argmax(n1))]), float(c["x"][int(np.argmax(n2))]), overlap]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c = state.compiled.data

        def rhs(_t: float, y: Arr) -> Arr:
            return crossdiff_rhs(y, c)

        sol = solve_ivp(rhs, (0.0, c["dt"]), state.data["y"], method="BDF", jac_sparsity=c["sparsity"],
                        rtol=1e-8, atol=1e-10)
        if not sol.success:
            raise RuntimeError(f"the integration failed: {sol.message}")
        state.data["y"] = np.maximum(sol.y[:, -1], 0.0)
        state.time = (state.step + 1) * c["dt"]
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c = state.compiled.data
        n1, n2 = self._parts(state)
        row = self._row(state)
        return {"species1_total": row[0], "species2_total": row[1], "species1_peak": float(n1.max()),
                "species2_peak": float(n2.max()), "species1_peak_position": row[2],
                "species2_peak_position": row[3], "overlap": row[4],
                "residual": float(np.abs(crossdiff_rhs(state.data["y"], c)).max())}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        """The density profiles at the end of the run, one entry per cell."""
        n1, n2 = self._parts(state)
        return {"position": state.compiled.data["x"].copy(), "species1": n1.copy(), "species2": n2.copy()}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
