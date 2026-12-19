"""Engine E4, the leaky competing accumulator of M. Usher and
J. L. McClelland (Psychological Review 108 (2001) 550-592).

Executes :class:`~unde.spec.LeakyAccumulatorRule` with no network.  One
run is one trial: ``alternatives`` accumulators start at zero, the first
of them receives the stronger input ``rho_correct`` and the rest receive
``rho_other``, and every step applies Eq. 4,

    dx_i = [rho_i - k x_i - beta sum_{j != i} x_j] dt/tau
           + xi_i sqrt(dt/tau),      then x_i <- max(x_i, 0),

with Gaussian noise of standard deviation ``noise`` on each unit.  The
truncation at zero is the source's own way (Section 2, Eq. 4) of keeping
negative activations from boosting their competitors; the ``linear``
variant drops it, which makes the run follow Eq. 3 exactly.

For the first ``onset`` steps each unit instead receives the common
background input ``background``, which is how Fig. 1 starts its units
off before the stimulus arrives.

A trial ends as soon as the response criterion is met: with
``difference_criterion`` set, when the most active unit leads the next
most active one by ``threshold`` (the most-minus-next criterion of the
Hick's law section), otherwise when any unit reaches ``threshold``.  A
threshold of zero means no criterion at all, which is the
time-controlled task of Sections 3 and 4: the run then lasts for its
whole step budget and the response is whichever unit is most active at
the end.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import LeakyAccumulatorRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("alternatives", "rho_correct", "rho_other", "leak", "inhibition", "noise", "dt_tau",
         "threshold", "background", "onset")


class LeakyAccumulatorEngine(SteppedEngine):
    """Engine E4 for the leaky competing accumulator (see the module docstring)."""

    code = "E4"
    default_max_steps = 500
    substrate_kinds = ("none",)
    time_label = "Time (dt/tau steps)"

    def _values(self, params: dict[str, Any], rule: LeakyAccumulatorRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, LeakyAccumulatorRule)
        v = self._values(params, rule)
        if v["alternatives"] < 2 or v["alternatives"] != int(v["alternatives"]):
            raise ValueError(f"{spec.id}: there must be at least two alternatives to choose between")
        if v["rho_correct"] <= v["rho_other"]:
            raise ValueError(f"{spec.id}: the input to the correct alternative must be the stronger "
                             "one, or no accumulator carries the signal")
        if v["leak"] < 0 or v["inhibition"] < 0:
            raise ValueError(f"{spec.id}: the leak and the inhibition are both non-negative in the "
                             "source's parameter range (Section 2)")
        if v["noise"] < 0:
            raise ValueError(f"{spec.id}: the noise must not be negative")
        if not 0 < v["dt_tau"] <= 0.5:
            raise ValueError(f"{spec.id}: the Euler step dt/tau must be positive and well below 1 "
                             "(footnote 3 uses 0.1)")
        if v["onset"] < 0 or v["onset"] != int(v["onset"]):
            raise ValueError(f"{spec.id}: the number of background steps before the stimulus must be "
                             "a whole number of steps")
        if v["background"] < 0:
            raise ValueError(f"{spec.id}: the background input must not be negative")
        if v["threshold"] < 0:
            raise ValueError(f"{spec.id}: the response threshold must not be negative; zero means a "
                             "time-controlled task with no criterion")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, LeakyAccumulatorRule)
        v = self._values(params, rule)
        n = int(v["alternatives"])
        rho = np.full(n, v["rho_other"], dtype=np.float64)
        rho[0] = v["rho_correct"]
        before = np.full(n, v["background"], dtype=np.float64)
        return {**v, "n": n, "rho": rho, "background_input": before, "onset": int(v["onset"]),
                "linear": rule.linear, "difference": rule.difference_criterion}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("correct unit", "best other unit", "most minus next", "most active unit")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        state.data.update(x=np.zeros(c["n"], dtype=np.float64), rng=generator(state.seed),
                          steps=0, decided=-1, decided_at=-1)

    @staticmethod
    def _summary(x: NDArray[np.float64]) -> tuple[float, float, float, float]:
        order = np.argsort(x)[::-1]
        best, second = float(x[order[0]]), float(x[order[1]])
        other = float(x[1:].max())
        return float(x[0]), other, best - second, best

    def _row(self, state: SteppedState) -> list[float]:
        return list(self._summary(state.data["x"]))

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        x: NDArray[np.float64] = d["x"]
        total = x.sum()
        # Eq. 4: every unit is inhibited by the sum of all the others.  Before the
        # stimulus arrives every unit receives the same background input (Fig. 1).
        rho = c["background_input"] if d["steps"] < c["onset"] else c["rho"]
        drive = rho - c["leak"] * x - c["inhibition"] * (total - x)
        noise = d["rng"].normal(0.0, c["noise"], size=c["n"]) if c["noise"] > 0 else 0.0
        x = x + drive * c["dt_tau"] + noise * np.sqrt(c["dt_tau"])
        if not c["linear"]:
            np.maximum(x, 0.0, out=x)
        d["x"] = x
        d["steps"] += 1
        state.time = float(d["steps"])
        if c["threshold"] > 0:
            order = np.argsort(x)[::-1]
            lead = float(x[order[0]] - x[order[1]]) if c["difference"] else float(x[order[0]])
            if lead >= c["threshold"]:
                d["decided"] = int(order[0])
                d["decided_at"] = d["steps"]
                return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        x: NDArray[np.float64] = d["x"]
        correct, other, lead, best = self._summary(x)
        chosen = d["decided"] if d["decided"] >= 0 else int(np.argmax(x))
        return {"chosen": chosen,
                "chose_correct": chosen == 0,
                "reached_threshold": d["decided"] >= 0,
                "decision_steps": float(d["decided_at"]) if d["decided_at"] > 0 else float("nan"),
                "steps_taken": d["steps"],
                "correct_activation": correct,
                "best_other_activation": other,
                "most_minus_next": lead,
                "most_active": best,
                "difference": correct - other,
                "net_leak": c["leak"] - c["inhibition"]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"activation": np.asarray(state.data["x"], dtype=np.float64)}
