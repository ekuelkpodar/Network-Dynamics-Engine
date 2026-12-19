"""Engine E4, biased assimilation and polarization (P. Dandekar, A. Goel
and D. T. Lee, PNAS 110 (2013)).

Executes :class:`~unde.spec.BiasedAssimilationRule` with no network: the
two-island network of Definition 4.1 is built from the parameters.  One
step is one synchronous round of Eq. 2.3 (Eq. 2.2 when the bias is 0).
The ``environment`` variant follows one person facing a fixed
environment (Eq. 2.4, Section 2.4) and the ``flocking`` variant replaces
the update with the flocking process of Definition 3.2 over the whole
population.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_assimilation import (
    assimilation_gdi,
    assimilation_ndi,
    assimilation_step,
    assimilation_two_island,
)
from ..run.config import InitSpec, StopSpec
from ..spec import BiasedAssimilationRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("n1", "n2", "ps", "pd", "bias", "self_weight", "x0", "env", "flock")


class BiasedAssimilationEngine(SteppedEngine):
    """Engine E4 for biased opinion formation (see the module docstring)."""

    code = "E4"
    default_max_steps = 200
    substrate_kinds = ("none",)
    time_label = "Round"

    def _values(self, params: dict[str, Any], rule: BiasedAssimilationRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, BiasedAssimilationRule)
        v = self._values(params, rule)
        if v["bias"] < 0 or v["self_weight"] < 0:
            raise ValueError(f"{spec.id}: the bias and the self-weight must not be negative")
        if not 0 < v["x0"] < 1 or not 0 < v["env"] < 1 or not 0 <= v["flock"] <= 1:
            raise ValueError(f"{spec.id}: the starting opinion and the environment must be strictly "
                             "between 0 and 1, and the flocking fraction between 0 and 1")
        if rule.environment:
            return
        for k in ("n1", "n2"):
            if v[k] != int(v[k]) or not 4 <= v[k] <= 400:
                raise ValueError(f"{spec.id}: each island needs a whole number of people from 4 to 400")
        if not 0 < v["pd"] < v["ps"] < 1:
            raise ValueError(f"{spec.id}: Definition 4.1 asks for 0 < pd < ps < 1")
        assimilation_two_island(int(v["n1"]), int(v["n2"]), v["ps"], v["pd"])  # raises if it cannot be built

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, BiasedAssimilationRule)
        v = self._values(params, rule)
        if rule.environment:
            w = np.zeros((1, 1))
        else:
            w = assimilation_two_island(int(v["n1"]), int(v["n2"]), v["ps"], v["pd"])
        return {**v, "w": w, "environment": rule.environment, "flocking": rule.flocking,
                "homophily": v["ps"] / v["pd"] if v["pd"] > 0 else float("inf")}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("island 1 mean opinion", "island 2 mean opinion", "network disagreement index",
                "global disagreement index")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        if c["environment"]:
            state.data["x"] = np.array([c["x0"]])
        else:
            n1, n2 = int(c["n1"]), int(c["n2"])
            state.data["x"] = np.concatenate((np.full(n1, c["x0"]), np.full(n2, 1 - c["x0"])))

    def _row(self, state: SteppedState) -> list[float]:
        c, x = state.compiled.data, state.data["x"]
        if c["environment"]:
            return [float(x[0]), float("nan"), 0.0, 0.0]
        n1 = int(c["n1"])
        return [float(x[:n1].mean()), float(x[n1:].mean()), assimilation_ndi(x, c["w"]),
                assimilation_gdi(x)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, x = state.compiled.data, state.data["x"]
        if c["environment"]:  # Eq. 2.4: one person, a fixed environment of average opinion s
            w, b, s = c["self_weight"], c["bias"], c["env"]
            up, dn = x**b * s, (1 - x) ** b * (1 - s)
            x = (w * x + up) / (w + up + dn)
        elif c["flocking"]:  # Definition 3.2 with S = V
            x = (1 - c["flock"]) * x + c["flock"] * float(x.mean())
        else:
            x = assimilation_step(x, c["w"], c["bias"], c["self_weight"])
        state.data["x"] = x
        state.time = float(state.step + 1)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, x = state.compiled.data, state.data["x"]
        row = self._row(state)
        out: dict[str, Any] = {"island1_mean": row[0], "island2_mean": row[1], "ndi": row[2], "gdi": row[3],
                               "spread": float(x.max() - x.min())}
        if not c["environment"]:
            start = np.concatenate((np.full(int(c["n1"]), c["x0"]), np.full(int(c["n2"]), 1 - c["x0"])))
            out["polarizing"] = bool(row[2] > assimilation_ndi(start, c["w"]) + 1e-12)
            out["homophily"] = c["homophily"]
            out["consensus_bias_bound"] = 2.0 / (c["homophily"] + 1.0)  # Theorem 4, case 3
        return out

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        """Everyone's opinion at the end of the run."""
        return {"opinion": state.data["x"].copy()}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
