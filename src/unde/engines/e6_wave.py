"""Engine E6, the travelling fitness wave of beneficial mutation-selection
balance (Desai and Fisher, Genetics 176 (2007) 1759).

Executes :class:`~unde.spec.FitnessWaveRule`.  The population is kept as
counts per number of beneficial mutations k.  Each Wright-Fisher
generation draws N offspring from a multinomial whose weights are
n_k (1 + s (k - mean k)) (the linearised fitness the source uses, valid
while the lead q s is small), with a share U_b of each class's offspring
moved one class up.  The class axis is shifted whenever the least-fit
occupied class moves, so its length stays bounded.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import FitnessWaveRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("population", "mutation", "selection", "generations", "chunk")
WIDTH = 256


class Wave:
    """Counts of individuals by number of beneficial mutations."""

    def __init__(self, n: int, u: float, s: float, rng: np.random.Generator) -> None:
        self.N, self.u, self.s, self.rng = n, u, s, rng
        self.counts = np.zeros(WIDTH, np.int64)
        self.counts[0] = n
        self.offset = 0                    # mutations carried by class 0 of the array
        self.k = np.arange(WIDTH, dtype=np.float64)

    def mean(self) -> float:
        return float(self.offset + (self.k * self.counts).sum() / self.N)

    def lead(self) -> float:
        top = int(np.flatnonzero(self.counts)[-1])
        return float(self.offset + top) - self.mean()

    def generation(self) -> None:
        c = self.counts
        m = (self.k * c).sum() / self.N
        w = np.maximum(c * (1.0 + self.s * (self.k - m)), 0.0)
        p = w / w.sum()
        q = (1.0 - self.u) * p
        q[1:] += self.u * p[:-1]
        self.counts = self.rng.multinomial(self.N, q / q.sum())
        low = int(np.flatnonzero(self.counts)[0])
        if low > 0:
            self.counts = np.concatenate([self.counts[low:], np.zeros(low, np.int64)])
            self.offset += low
        if self.counts[-2:].any():
            raise RuntimeError("fitness distribution wider than the class axis")


def speed_and_lead(times: Any, mean_k: Any, leads: Any, s: float, skip: float = 1 / 3
                   ) -> tuple[float, float]:
    """Speed v (fitness per generation) from a straight-line fit of s times the mean
    number of mutations after the first ``skip`` of the run, and the mean lead q."""
    t, m, q = (np.asarray(x, dtype=np.float64) for x in (times, mean_k, leads))
    keep = t >= t[-1] * skip
    v = float(np.polyfit(t[keep], s * m[keep], 1)[0])
    return v, float(q[keep].mean())


class FitnessWaveEngine(SteppedEngine):
    """Engine E6 for the fitness wave (see the module docstring)."""

    code = "E6"
    default_max_steps = 10_000_000
    time_label = "Generations"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: FitnessWaveRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, FitnessWaveRule)
        v = self._values(params, rule)
        for name in ("population", "generations", "chunk"):
            if v[name] != int(v[name]) or v[name] < 1:
                raise ValueError(f"{spec.id}: {name} must be a positive whole number")
        if not 0.0 <= v["mutation"] <= 1.0:
            raise ValueError(f"{spec.id}: the mutation rate must lie in [0, 1]")
        if not 0.0 < v["selection"] < 0.2:
            raise ValueError(f"{spec.id}: s must be small and positive (0 < s < 0.2)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return self._values(params, rule)

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("mean beneficial mutations", "lead q (most-fit minus mean)",
                "classes occupied")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        state.data.update(wave=Wave(int(c["population"]), c["mutation"], c["selection"],
                                    generator(state.seed)), done=0)

    def _row(self, state: SteppedState) -> list[float]:
        w: Wave = state.data["wave"]
        return [w.mean(), w.lead(), float(np.count_nonzero(w.counts))]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        w: Wave = d["wave"]
        n = min(int(c["chunk"]), int(c["generations"]) - d["done"])
        for _ in range(n):
            w.generation()
        d["done"] += n
        state.time = float(d["done"])
        return "absorbed" if d["done"] >= int(c["generations"]) else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c = state.compiled.data
        w: Wave = state.data["wave"]
        out: dict[str, Any] = {"generations": state.data["done"], "mean_mutations": w.mean(),
                               "lead": w.lead()}
        if len(state.times) >= 6:
            rows = np.asarray(state.rows)
            v, q = speed_and_lead(state.times, rows[:, 0], rows[:, 1], c["selection"])
            out.update(speed=v, mean_lead=q)
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        w: Wave = state.data["wave"]
        top = int(np.flatnonzero(w.counts)[-1]) + 1
        return {"class_mutations": np.arange(w.offset, w.offset + top),
                "class_counts": w.counts[:top].copy()}
