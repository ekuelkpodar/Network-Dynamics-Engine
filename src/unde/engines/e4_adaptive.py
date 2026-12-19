"""Engine E4, an epidemic with adaptive contact behaviour (E. P. Fenichel
et al., PNAS 108 (2011)).

Executes :class:`~unde.spec.AdaptiveContactRule` with no network.  Each
step is one day.  Susceptibles choose their contacts by solving Eq. 6
over a planning horizon of tau days with today's S, I and Z expected to
persist; infected and recovered make b_h/2 contacts.  The population then
moves by the daily probabilities P_i (Eq. 5) and P_z = 1 - e^(-v).  The
``ex-ante`` variant is the classic model of Fig. 1, where everyone keeps
the pre-epidemic contacts c = b_s/2.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_adaptive import adaptive_infection_probability, adaptive_susceptible_contacts
from ..run.config import InitSpec, StopSpec
from ..spec import AdaptiveContactRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("b_s", "b_i", "gamma", "discount", "beta", "v", "horizon", "i0")


class AdaptiveContactEngine(SteppedEngine):
    """Engine E4 for the adaptive epi-economic model (see the module docstring)."""

    code = "E4"
    default_max_steps = 400
    substrate_kinds = ("none",)
    time_label = "Day"

    def _values(self, params: dict[str, Any], rule: AdaptiveContactRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, AdaptiveContactRule)
        v = self._values(params, rule)
        if not 0 < v["b_i"] <= v["b_s"]:
            raise ValueError(f"{spec.id}: the source assumes 0 < b_i <= b_s = b_z")
        if not 0 < v["gamma"] or not 0 < v["discount"] <= 1 or v["beta"] < 0 or v["v"] <= 0:
            raise ValueError(f"{spec.id}: gamma and v must be positive, 0 < discount <= 1, beta >= 0")
        if v["horizon"] != int(v["horizon"]) or not 0 <= v["horizon"] <= 400:
            raise ValueError(f"{spec.id}: the planning horizon must be a whole number of days from 0 to 400")
        if not 0 < v["i0"] < 1:
            raise ValueError(f"{spec.id}: the initial infected share must be between 0 and 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, AdaptiveContactRule)
        return {**self._values(params, rule), "ex_ante": rule.ex_ante}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("susceptible", "infected", "recovered", "susceptible contacts")

    def _contacts(self, c: dict[str, Any], s: float, i: float, z: float) -> tuple[float, float, float]:
        if c["ex_ante"]:
            return c["b_s"] / 2, c["b_s"] / 2, c["b_s"] / 2
        cs = adaptive_susceptible_contacts(s, i, z, b_s=c["b_s"], b_i=c["b_i"], b_z=c["b_s"], gamma=c["gamma"],
                                           discount=c["discount"], beta=c["beta"], v=c["v"],
                                           horizon=int(c["horizon"]))
        return cs, c["b_i"] / 2, c["b_s"] / 2

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        s, i, z = 1.0 - c["i0"], c["i0"], 0.0
        state.data.update(x=(s, i, z), cs=self._contacts(c, s, i, z)[0], peak=(i, 0), cmin=np.inf)

    def _row(self, state: SteppedState) -> list[float]:
        s, i, z = state.data["x"]
        return [s, i, z, state.data["cs"]]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        s, i, z = d["x"]
        cs, ci, cz = self._contacts(c, s, i, z)
        p = adaptive_infection_probability(cs, cs, s, i, z, ci, cz, c["beta"])
        new, rec = s * p, i * -math.expm1(-c["v"])
        s, i, z = s - new, i + new - rec, z + rec
        d["x"], d["cs"] = (s, i, z), cs
        d["cmin"] = min(d["cmin"], cs)
        if i > d["peak"][0]:
            d["peak"] = (i, state.step + 1)
        state.time = float(state.step + 1)
        return "absorbed" if i < 1e-9 else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        s = d["x"][0]
        return {
            "ever_infected": float(1.0 - s), "peak_prevalence": float(d["peak"][0]), "peak_day": int(d["peak"][1]),
            "min_susceptible_contacts": float(d["cmin"]),
            "classic_r0": c["beta"] * c["b_s"] / 2 / c["v"],
            "infected_r0": c["beta"] * (c["b_s" if c["ex_ante"] else "b_i"] / 2) / c["v"],
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
