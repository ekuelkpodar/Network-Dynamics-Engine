"""Engine E3, second-order consensus (W. Ren and E. Atkins, Int. J. Robust
Nonlinear Control 17 (2007)).

Executes :class:`~unde.spec.SecondOrderConsensusRule`.  The linear flow
[x; z]' = G [x; z] (Eq. 5, or S of Eq. 13) is advanced exactly by the matrix
exponential e^(G dt).  Initial values follow Sec. 4's examples, x_i(0) =
0.2 (i - 1) and z_i(0) = 0.1 (i - 1), unless initial values are given (then
they are the positions and the velocities start at 0.1 (i - 1)).  The run
stops when positions and velocities agree to 1e-9 of their initial spread.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.linalg as sla
from numpy.typing import NDArray

from ..analytic_second_order import (
    ra_gamma_bound,
    ra_matrix_g,
    ra_matrix_l,
    ra_reaches_consensus,
)
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SecondOrderConsensusRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

MAX_N = 600


class SecondOrderConsensusEngine(SteppedEngine):
    """Engine E3 for second-order consensus (see the module docstring)."""

    code = "E3"
    default_max_steps = 20_000
    time_label = "Time"
    allow_directed = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SecondOrderConsensusRule)
        if float(params[rule.gamma_param]) <= 0:
            raise ValueError(f"{spec.id}: {rule.gamma_param} must be positive")
        if float(params[rule.damping_param]) < 0:
            raise ValueError(f"{spec.id}: {rule.damping_param} must not be negative")
        if float(params[rule.dt_param]) <= 0:
            raise ValueError(f"{spec.id}: {rule.dt_param} must be positive")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, SecondOrderConsensusRule)
        n = int(graph.n_nodes)
        if not 2 <= n <= MAX_N:
            raise ValueError(f"{spec.id}: the network needs 2 to {MAX_N} nodes")
        a = np.asarray(graph.to_scipy().toarray().T, np.float64)  # a[i, j] > 0: i hears j
        np.fill_diagonal(a, 0.0)
        l_mat = ra_matrix_l(a)
        gamma, alpha, dt = (float(params[rule.gamma_param]), float(params[rule.damping_param]),
                            float(params[rule.dt_param]))
        g = ra_matrix_g(l_mat, gamma, alpha)
        return {"n": n, "L": l_mat, "gamma": gamma, "alpha": alpha, "dt": dt, "flow": sla.expm(g * dt)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("spread of the positions", "spread of the velocities", "mean velocity")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.data["n"]
        idx = np.arange(n, dtype=np.float64)
        x = (np.asarray(init.values, np.float64).copy()
             if init.mode == "values" and init.values is not None and len(init.values) == n else 0.2 * idx)
        z = 0.1 * idx
        scale = max(float(np.ptp(x)), float(np.ptp(z)), 1e-300)
        state.data.update(x0=x.copy(), z0=z.copy(), w=np.concatenate([x, z]), scale=scale, agreed=False)

    def _row(self, state: SteppedState) -> list[float]:
        n = state.compiled.data["n"]
        w = state.data["w"]
        return [float(np.ptp(w[:n])), float(np.ptp(w[n:])), float(w[n:].mean())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        d["w"] = c["flow"] @ d["w"]
        state.time = (state.step + 1) * c["dt"]
        n = c["n"]
        if not np.all(np.isfinite(d["w"])):
            return "diverged"
        if max(float(np.ptp(d["w"][:n])), float(np.ptp(d["w"][n:]))) <= 1e-9 * d["scale"]:
            d["agreed"] = True
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        n = c["n"]
        return {"agreed": bool(d["agreed"]),
                "predicted_consensus": ra_reaches_consensus(c["L"], c["gamma"], c["alpha"]),
                "gamma_bound": ra_gamma_bound(c["L"]),
                "position_spread": float(np.ptp(d["w"][:n])), "velocity_spread": float(np.ptp(d["w"][n:])),
                "mean_velocity": float(d["w"][n:].mean())}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        n = state.compiled.data["n"]
        w = state.data["w"]
        return {"position": w[:n].copy(), "velocity": w[n:].copy(), "initial_position": state.data["x0"].copy()}
