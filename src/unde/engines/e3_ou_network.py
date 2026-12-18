"""Engine E3, linear stochastic network (R. F. Galan, PLoS ONE 3 (2008)
e2148).

Executes :class:`~unde.spec.LinearNoisyNetworkRule` with no network: the
lattice is built from the parameters, its couplings drawn once per run from
the seed (Numerical details).  The engine accumulates the activity's
covariance (Eq. 4) as it runs and compares it at the end with the
covariance predicted from the couplings alone (Eq. 10).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_ou_network import (
    galan_covariance,
    galan_kernel_matrix,
    galan_matrix_a,
    galan_modes,
    galan_subspace_overlap,
)
from ..run.config import InitSpec, StopSpec
from ..spec import LinearNoisyNetworkRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

MAX_SIDE = 40
VARIABILITY = 0.25


class LinearNoisyNetworkEngine(SteppedEngine):
    """Engine E3 for the linear stochastic network (see the module docstring)."""

    code = "E3"
    default_max_steps = 20_000
    substrate_kinds = ("none",)
    time_label = "Time"

    def _values(self, params: dict[str, Any], rule: LinearNoisyNetworkRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in
                ("side", "period", "width", "gain", "decay", "noise", "dt")}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, LinearNoisyNetworkRule)
        v = self._values(params, rule)
        if v["side"] != int(v["side"]) or not 2 <= v["side"] <= MAX_SIDE:
            raise ValueError(f"{spec.id}: {rule.side_param} must be a whole number from 2 to {MAX_SIDE}")
        if min(v["period"], v["width"], v["dt"]) <= 0 or v["gain"] < 0 or v["noise"] < 0:
            raise ValueError(f"{spec.id}: period, width and dt must be positive, gain and noise not negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, LinearNoisyNetworkRule)
        v = self._values(params, rule)
        return {**v, "L": int(v["side"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("mean activity", "spread of the activity", "projection on the first predicted pattern")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 407])))
        w = galan_kernel_matrix(c["L"], c["period"], c["width"], VARIABILITY, c["gain"], rng)
        a = galan_matrix_a(w, c["decay"], c["dt"])
        n = a.shape[0]
        q = (c["noise"] * c["dt"]) ** 2 * np.eye(n)
        lam = np.linalg.eigvals(a)
        stable = float(np.abs(lam).max()) < 1.0
        pred = galan_covariance(a, q) if stable else None
        first = galan_modes(pred)[1][:, 0] if pred is not None else np.zeros(n)
        state.data.update(rng=rng, A=a, u=np.zeros(n), S=np.zeros((n, n)), count=0, pred=pred, first=first,
                          radius=float(np.abs(lam).max()), sd=c["noise"] * c["dt"])

    def _row(self, state: SteppedState) -> list[float]:
        u = state.data["u"]
        return [float(u.mean()), float(u.std()), float(u @ state.data["first"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        d["u"] = d["A"] @ d["u"] + d["rng"].normal(0.0, d["sd"], len(d["u"]))
        d["S"] += np.outer(d["u"], d["u"])
        d["count"] += 1
        state.time = state.compiled.data["dt"] * (state.step + 1)
        return None if np.all(np.isfinite(d["u"])) else "diverged"

    def _estimate(self, state: SteppedState) -> NDArray[np.float64]:
        d = state.data
        out: NDArray[np.float64] = d["S"] / max(d["count"], 1)
        return out

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        out: dict[str, Any] = {"spectral_radius": d["radius"], "stable": d["radius"] < 1.0, "samples": d["count"]}
        if d["pred"] is not None and d["count"] > 1:
            est, pred = self._estimate(state), d["pred"]
            iu = np.triu_indices(len(d["u"]))
            out["covariance_correlation"] = float(np.corrcoef(est[iu], pred[iu])[0, 1])
            ve, vp = galan_modes(est)[0], galan_modes(pred)[0]
            out["eigenvalue_correlation"] = float(np.corrcoef(ve, vp)[0, 1])
            out["dominant_modes"], out["dominant_subspace_overlap"] = galan_subspace_overlap(est, pred)
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"activity": d["u"].copy(), "first_predicted_pattern": d["first"].copy(),
                "observed_variance": np.diag(self._estimate(state)).copy(),
                "predicted_variance": (np.diag(d["pred"]).copy() if d["pred"] is not None
                                       else np.full(len(d["u"]), np.nan))}
