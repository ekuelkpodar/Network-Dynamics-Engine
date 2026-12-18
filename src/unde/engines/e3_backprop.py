"""Engine E3, back-propagation (D. E. Rumelhart, G. E. Hinton and R. J.
Williams, Nature 323 (1986)).

Executes :class:`~unde.spec.BackpropagationRule` with no network: a
layered net (inputs, one hidden layer, one output) learns the mirror
symmetry task of Fig. 1.  One step is one sweep through all 2^n cases
with Eq. (9).  It stops when every case is classified correctly (output on
the target's side of 0.5).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_backprop import bp_error, bp_forward, bp_sweep, bp_symmetry_cases
from ..run.config import InitSpec, StopSpec
from ..spec import BackpropagationRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

MAX_INPUTS = 14


class BackpropagationEngine(SteppedEngine):
    """Engine E3 for back-propagation (see the module docstring)."""

    code = "E3"
    default_max_steps = 20_000
    substrate_kinds = ("none",)
    time_label = "Sweep"

    def _values(self, params: dict[str, Any], rule: BackpropagationRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in
                ("inputs", "hidden", "rate", "momentum", "init")}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, BackpropagationRule)
        v = self._values(params, rule)
        if v["inputs"] != int(v["inputs"]) or not 2 <= v["inputs"] <= MAX_INPUTS or int(v["inputs"]) % 2:
            raise ValueError(f"{spec.id}: {rule.inputs_param} must be an even whole number from 2 to "
                             f"{MAX_INPUTS}")
        if v["hidden"] != int(v["hidden"]) or v["hidden"] < 1:
            raise ValueError(f"{spec.id}: {rule.hidden_param} must be a whole number of at least 1")
        if v["rate"] <= 0 or not 0 <= v["momentum"] < 1 or v["init"] < 0:
            raise ValueError(f"{spec.id}: the rate must be positive, the momentum in [0, 1) and the "
                             "initial range not negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, BackpropagationRule)
        v = self._values(params, rule)
        x, d = bp_symmetry_cases(int(v["inputs"]))
        return {**v, "x": x, "d": d, "n": int(v["inputs"]), "h": int(v["hidden"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("total error E", "share of cases classified correctly")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 495])))
        a = c["init"]
        w = [rng.uniform(-a, a, (c["n"] + 1, c["h"])), rng.uniform(-a, a, (c["h"] + 1, 1))]
        state.data.update(w=w, dw=[np.zeros_like(m) for m in w], w0=[m.copy() for m in w])

    def _correct(self, state: SteppedState) -> float:
        c = state.compiled.data
        y = bp_forward(state.data["w"], c["x"])[-1]
        return float((np.abs(y - c["d"]) < 0.5).mean())

    def _row(self, state: SteppedState) -> list[float]:
        c = state.compiled.data
        return [bp_error(state.data["w"], c["x"], c["d"]), self._correct(state)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        d["w"], d["dw"] = bp_sweep(d["w"], d["dw"], c["x"], c["d"], c["rate"], c["momentum"])
        state.time = float(state.step + 1)
        return "absorbed" if self._correct(state) == 1.0 else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        w_in = d["w"][0][:-1]
        n = c["n"]
        half, mirror = w_in[: n // 2], w_in[n // 2:][::-1]
        anti = float(np.abs(half + mirror).max() / max(float(np.abs(half).max()), 1e-12))
        out: dict[str, Any] = {"sweeps": int(state.time), "error": bp_error(d["w"], c["x"], c["d"]),
                               "share_correct": self._correct(state), "learned": self._correct(state) == 1.0,
                               "mirror_asymmetry": anti}
        if c["h"] == 2:
            out["hidden_weight_correlation"] = float(np.corrcoef(w_in[:, 0], w_in[:, 1])[0, 1])
        return out

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        """The final weights: input-to-hidden (rows: inputs then the bias)
        and hidden-to-output, flattened by row."""
        w = state.data["w"]
        return {"input_hidden": w[0].ravel().copy(), "hidden_output": w[1].ravel().copy()}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
