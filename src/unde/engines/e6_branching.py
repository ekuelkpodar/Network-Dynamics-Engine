"""Engine E6: branching processes in discrete generations."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..run.config import InitSpec, StopSpec
from ..spec import BranchingRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

#: a generation larger than this ends the run with reason ``size-limit``
MAX_POPULATION = 10**15


class BranchingEngine(SteppedEngine):
    """Engine E6.  ``InitSpec.count`` is the number of individuals in generation 0."""

    code = "E6"
    default_max_steps = 1_000
    time_label = "Generation"
    substrate_kinds = ("none",)
    init_modes = ("random",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, BranchingRule)
        t = np.asarray(params[rule.offspring], np.float64)
        if np.any(t < 0) or abs(t.sum() - 1.0) > 1e-9:
            raise ValueError(f"{spec.id}: offspring probabilities must be non-negative and sum to 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        t = np.asarray(params[rule.offspring], np.float64)
        return {"t": t / t.sum(), "k": np.arange(t.size, dtype=np.int64)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("population", "total so far")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        if init.mode != "random":
            raise ValueError("a branching process starts from a number of individuals: "
                             "use init mode 'random' with a count")
        state.data.update(rng=generator(state.seed), z=int(init.count), total=int(init.count),
                          z0=int(init.count), extinct_at=None)

    def _row(self, state: SteppedState) -> list[float]:
        return [float(state.data["z"]), float(state.data["total"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled, state.data
        counts = d["rng"].multinomial(d["z"], c.data["t"])
        z = int(counts @ c.data["k"])
        state.time = float(state.step + 1)
        d["z"] = z
        d["total"] += z
        if z == 0:
            d["extinct_at"] = state.step + 1
            return "absorbed"
        if z > MAX_POPULATION:
            return "size-limit"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        gone = d["extinct_at"] is not None
        return {"extinct": int(gone),
                "extinction_generation": float(d["extinct_at"]) if gone else float("nan"),
                "final_population": d["z"], "total_progeny": d["total"],
                "generations": state.step}
