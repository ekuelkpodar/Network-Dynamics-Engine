"""Engine E6, Henrich's model of skill transmission in a population of
social learners (Am. Antiquity 69 (2004) 197).

Executes :class:`~unde.spec.SkillTransmissionRule`.  Each generation every
learner picks a model: the most skilled individual of the previous
generation, or (with probability 1 - p, the vertical variant) their own
parent, a uniformly random member of the previous generation.  The learner's
skill is the model's skill minus alpha plus beta times a standard Gumbel
(maximum) variate, whose mode is 0 and mean the Euler-Gamma constant, or a
standard logistic variate (mean 0) in the logistic version.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SkillTransmissionRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("alpha", "beta", "learners", "vertical_share", "initial", "generations")


def errors(rng: np.random.Generator, noise: str, beta: float, n: int) -> NDArray[np.float64]:
    """Copying errors measured from the model's skill minus alpha."""
    if noise == "logistic":
        return beta * rng.logistic(0.0, 1.0, n)
    return beta * rng.gumbel(0.0, 1.0, n)


def next_generation(rng: np.random.Generator, z: NDArray[np.float64], alpha: float, beta: float,
                    p: float, noise: str) -> NDArray[np.float64]:
    """Skills of the next generation (same size as ``z``)."""
    n = z.size
    model = np.full(n, z.max())
    if p < 1.0:
        parent = rng.random(n) >= p
        model[parent] = z[rng.integers(0, n, int(parent.sum()))]
    return model - alpha + errors(rng, noise, beta, n)


class SkillTransmissionEngine(SteppedEngine):
    """Engine E6 for Henrich's skill transmission model (see the module docstring)."""

    code = "E6"
    default_max_steps = 1_000_000
    time_label = "Generations"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: SkillTransmissionRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SkillTransmissionRule)
        v = self._values(params, rule)
        for name in ("learners", "generations"):
            if v[name] != int(v[name]) or v[name] < 1:
                raise ValueError(f"{spec.id}: {name} must be a positive whole number")
        if not 0.0 <= v["vertical_share"] <= 1.0:
            raise ValueError(f"{spec.id}: the share copying the most skilled must lie in [0, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return {**self._values(params, rule), "noise": rule.noise}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("mean skill", "highest skill", "lowest skill")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        z = c["initial"] - c["alpha"] + errors(rng, c["noise"], c["beta"], int(c["learners"]))
        state.data.update(rng=rng, z=z, start=float(z.mean()))

    def _row(self, state: SteppedState) -> list[float]:
        z = state.data["z"]
        return [float(z.mean()), float(z.max()), float(z.min())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        d["z"] = next_generation(d["rng"], d["z"], c["alpha"], c["beta"], c["vertical_share"],
                                 c["noise"])
        state.time = float(state.step + 1)
        return "absorbed" if state.step + 1 >= int(c["generations"]) else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        g = max(state.step, 1)
        return {"generations": state.step, "mean_skill": float(d["z"].mean()),
                "change_per_generation": (float(d["z"].mean()) - d["start"]) / g}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"skills": state.data["z"].copy()}
