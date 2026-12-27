"""Engine E6, the Yule process of meme variants (Adamic, Lento, Adar and Ng,
'Information evolution in social networks', WSDM 2016).

Executes :class:`~unde.spec.MemeMutationRule`.  Instances are kept as a flat
array of variant ids, so a uniform pick of an instance is a uniform index.
With variable fitness, a picked instance is accepted with probability
f / f_cap (rejection sampling), which picks instances in proportion to
their variant's fitness.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import MemeMutationRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("mutation", "fitness_spread", "copies", "steps")


def gini(counts: Any) -> float:
    """Gini coefficient of the variant sizes (0 if all equal, near 1 if one dominates)."""
    x = np.sort(np.asarray(counts, dtype=np.float64))
    n = x.size
    if n == 0 or x.sum() == 0:
        return 0.0
    i = np.arange(1, n + 1)
    return float((2 * (i * x).sum() / (n * x.sum())) - (n + 1) / n)


class Meme:
    """One meme's instances and variants."""

    def __init__(self, mu: float, spread: float, rng: np.random.Generator, capacity: int) -> None:
        self.mu, self.spread, self.rng = mu, spread, rng
        self.inst = np.zeros(max(capacity, 16), np.int64)
        self.n = 1
        self.count = [1]
        self.fit = [1.0]
        self.cap = 1.0 + 6.0 * spread

    def _new_fitness(self) -> float:
        if self.spread == 0.0:
            return 1.0
        return float(np.clip(self.rng.normal(1.0, self.spread), 0.01, self.cap))

    def copy(self) -> None:
        rng = self.rng
        while True:
            v = int(self.inst[rng.integers(self.n)])
            if self.spread == 0.0 or rng.random() * self.cap < self.fit[v]:
                break
        if rng.random() < self.mu:
            v = len(self.count)
            self.count.append(0)
            self.fit.append(self._new_fitness())
        if self.n >= self.inst.size:
            self.inst = np.concatenate([self.inst, np.zeros(self.inst.size, np.int64)])
        self.inst[self.n] = v
        self.n += 1
        self.count[v] += 1


class MemeMutationEngine(SteppedEngine):
    """Engine E6 for the Yule process of meme variants (see the module docstring)."""

    code = "E6"
    default_max_steps = 100_000
    time_label = "Copies"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: MemeMutationRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, MemeMutationRule)
        v = self._values(params, rule)
        for name in ("copies", "steps"):
            if v[name] != int(v[name]) or v[name] < 1:
                raise ValueError(f"{spec.id}: {name} must be a positive whole number")
        if not 0.0 <= v["mutation"] <= 1.0:
            raise ValueError(f"{spec.id}: the mutation rate must lie in [0, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return self._values(params, rule)

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("variants", "Gini coefficient of variant sizes", "share of the top variant")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        total = int(c["copies"])
        marks = np.unique(np.round(np.geomspace(1, total, int(c["steps"]))).astype(int))
        meme = Meme(c["mutation"], c["fitness_spread"], generator(state.seed), total + 1)
        state.data.update(meme=meme, marks=marks, done=0)

    def _row(self, state: SteppedState) -> list[float]:
        m: Meme = state.data["meme"]
        cnt = np.asarray(m.count)
        return [float(cnt.size), gini(cnt), float(cnt.max() / cnt.sum())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        m: Meme = d["meme"]
        target = int(d["marks"][state.step])
        while d["done"] < target:
            m.copy()
            d["done"] += 1
        state.time = float(d["done"])
        return "absorbed" if state.step + 1 >= d["marks"].size else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        m: Meme = state.data["meme"]
        cnt = np.asarray(m.count)
        return {"copies": state.data["done"], "variants": int(cnt.size), "gini": gini(cnt),
                "top_share": float(cnt.max() / cnt.sum()),
                "measured_mutation_rate": (cnt.size - 1) / max(state.data["done"], 1)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        m: Meme = state.data["meme"]
        return {"variant_sizes": np.asarray(m.count, np.int64),
                "variant_fitness": np.asarray(m.fit)}
