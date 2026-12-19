"""Engine E4, the decay of collective memory and attention (C. Candia,
C. Jara-Figueroa, C. Rodriguez-Sickert, A.-L. Barabasi and C. A. Hidalgo,
Nature Human Behaviour 3 (2019)).

Executes :class:`~unde.spec.CollectiveMemoryRule` with no network.  The
attention S paid to a cultural product is the sum of communicative memory
u, which fades at rate p and passes into cultural memory at rate r, and
cultural memory v, which fades at rate q (Eqs. 2-3).  Each step advances
the linear system exactly; the discrete variant uses the update the
source draws in Fig. 2a, u(t+1) = (1 - p - r) u(t), v(t+1) = (1 - q) v(t)
+ r u(t), one step per unit of time.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from ..analytic_memory import memory_critical_time, memory_exact_critical_time
from ..run.config import InitSpec, StopSpec
from ..spec import CollectiveMemoryRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState


class CollectiveMemoryEngine(SteppedEngine):
    """Engine E4 for communicative and cultural memory (see the module docstring)."""

    code = "E4"
    default_max_steps = 80
    substrate_kinds = ("none",)
    time_label = "Age (years)"

    def _values(self, params: dict[str, Any], rule: CollectiveMemoryRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in ("p", "q", "r", "n", "dt")}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, CollectiveMemoryRule)
        v = self._values(params, rule)
        if min(v["p"], v["q"], v["r"]) < 0 or v["n"] <= 0 or v["dt"] <= 0:
            raise ValueError(f"{spec.id}: the rates must not be negative; N and the step must be positive")
        if v["p"] + v["r"] == v["q"]:
            raise ValueError(f"{spec.id}: p + r must differ from q (Eqs. 5-6 divide by p + r - q)")
        if rule.discrete and (v["p"] + v["r"] > 1 or v["q"] > 1):
            raise ValueError(f"{spec.id}: the discrete update needs p + r <= 1 and q <= 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, CollectiveMemoryRule)
        v = self._values(params, rule)
        p, q, r = v["p"], v["q"], v["r"]
        a = np.array([[-(p + r), 0.0], [r, -q]])
        step = (np.eye(2) + a) if rule.discrete else expm(a * v["dt"])
        return {**v, "discrete": rule.discrete, "step": step}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("attention S", "communicative memory u", "cultural memory v")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        state.data.update(x=np.array([state.compiled.data["n"], 0.0]))

    def _row(self, state: SteppedState) -> list[float]:
        x = state.data["x"]
        return [float(x.sum()), float(x[0]), float(x[1])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c = state.compiled.data
        state.data["x"] = c["step"] @ state.data["x"]
        state.time = (state.step + 1) * (1.0 if c["discrete"] else c["dt"])
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c = state.compiled.data
        p, q, r = c["p"], c["q"], c["r"]
        out: dict[str, Any] = {"communicative_decay_rate": p + r, "cultural_decay_rate": q}
        if p > q > 0 and r > 0:
            out["critical_time"] = memory_critical_time(p, q, r)
            out["exact_critical_time"] = memory_exact_critical_time(p, q, r)
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
