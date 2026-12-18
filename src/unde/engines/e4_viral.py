"""Engine E4, HIV-1 decay after a protease inhibitor (A. S. Perelson,
A. U. Neumann, M. Markowitz, J. M. Leonard and D. D. Ho, Science 271
(1996)).

Executes :class:`~unde.spec.TargetCellViralRule` with no network.  At
t = 0 the drug takes effect on a patient at quasi steady state; a share
eta of the virions produced from then on are noninfectious (eta = 1 in
the source's analysis, note 9 for eta < 1).  Target cells stay at T0
(the source's assumption for the first week).  Each step advances the
linear system of Eqs. 3-5 exactly by its matrix exponential.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from ..analytic_viral import (
    viral_fit_eq6,
    viral_generation_time,
    viral_matrix,
    viral_sampling_days,
    viral_trajectory,
)
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, TargetCellViralRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState


class TargetCellViralEngine(SteppedEngine):
    """Engine E4 for virion clearance under a protease inhibitor (see the module docstring)."""

    code = "E4"
    default_max_steps = 168
    substrate_kinds = ("none",)
    time_label = "Time (days)"

    def _values(self, params: dict[str, Any], rule: TargetCellViralRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in ("c", "delta", "eta", "v0", "dt")}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, TargetCellViralRule)
        v = self._values(params, rule)
        if v["c"] <= 0 or v["delta"] <= 0 or v["c"] == v["delta"]:
            raise ValueError(f"{spec.id}: c and delta must be positive and different (Eq. 6 divides by c - delta)")
        if not 0 <= v["eta"] <= 1:
            raise ValueError(f"{spec.id}: {rule.eta_param} must be between 0 and 1")
        if v["v0"] <= 0 or v["dt"] <= 0:
            raise ValueError(f"{spec.id}: V0 and the step must be positive")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, TargetCellViralRule)
        v = self._values(params, rule)
        return {**v, "step": expm(viral_matrix(v["c"], v["delta"], v["eta"]) * v["dt"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("plasma virions", "infectious virions", "noninfectious virions", "infected cells (share of T0*)")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        state.data.update(x=np.array([1.0, 1.0, 0.0]))

    def _row(self, state: SteppedState) -> list[float]:
        c, x = state.compiled.data, state.data["x"]
        return [c["v0"] * (x[1] + x[2]), c["v0"] * x[1], c["v0"] * x[2], float(x[0])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c = state.compiled.data
        state.data["x"] = c["step"] @ state.data["x"]
        state.time = (state.step + 1) * c["dt"]
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c = state.compiled.data
        cc, d, eta = c["c"], c["delta"], c["eta"]
        t = viral_sampling_days()
        x = viral_trajectory(t, cc, d, eta)
        fc, fd, _ = viral_fit_eq6(t, x[:, 1] + x[:, 2])
        return {
            "virion_half_life_days": float(np.log(2) / cc), "infected_cell_half_life_days": float(np.log(2) / d),
            "virion_life_span_days": 1.0 / cc, "infected_cell_life_span_days": 1.0 / d,
            "generation_time_days": viral_generation_time(cc, d),
            "production_per_ml_per_day": cc * c["v0"],
            "fitted_c": fc, "fitted_delta": fd,
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
