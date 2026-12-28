"""Engine E9, intermittent search in one dimension with a static detection
phase (O. Benichou, C. Loverdo, M. Moreau and R. Voituriez, 'Intermittent
search strategies', Rev. Mod. Phys. 83 (2011) 81-129; Section IV.B and
Appendix A.1.a).

Executes :class:`~unde.spec.IntermittentSearchRule`.  A searcher alternates
two phases with exponentially distributed durations: a slow reactive phase
1 (mean tau1), here the static mode in which it does not move and detects a
target within distance a at rate k, and a fast relocation phase 2 (mean
tau2) of ballistic motion at speed V in a random direction, during which it
cannot detect.  The search domain is the segment [-b, b] around the target
with the symmetry conditions (A9)-(A10), i.e. a ring of circumference 2b
holding one target.  Searchers start uniformly in phase 1 - the average
that (A13) gives.

The run follows ``searchers`` independent searchers exactly, event by
event; one engine step is one phase of every searcher still looking.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_intermittent import (
    intermittent_static_1d_mean_time,
    intermittent_static_1d_mean_time_large_b,
    intermittent_static_1d_optimum,
)
from ..run.config import InitSpec, StopSpec
from ..spec import IntermittentSearchRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("tau1", "tau2", "radius", "half_length", "speed", "rate", "searchers")


def search_times(tau1: float, tau2: float, a: float, b: float, v: float, k: float, n: int,
                 rng: np.random.Generator) -> NDArray[np.float64]:
    """Search times of ``n`` independent searchers (all phases played to the end)."""
    x = rng.uniform(-b, b, n)
    t = np.zeros(n)
    alive = np.arange(n)
    while alive.size:
        found = _phase1(x, t, alive, tau1, a, k, rng)
        alive = alive[~found]
        _relocate(x, t, alive, tau2, b, v, rng)
    return t


class IntermittentSearchEngine(SteppedEngine):
    """Engine E9 for one-dimensional intermittent search (see the module docstring)."""

    code = "E9"
    default_max_steps = 10_000_000
    time_label = "Phases"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: IntermittentSearchRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, IntermittentSearchRule)
        v = self._values(params, rule)
        for name in ("tau1", "tau2", "radius", "speed", "rate"):
            if v[name] <= 0:
                raise ValueError(f"{spec.id}: {name} must be positive")
        if v["half_length"] <= v["radius"]:
            raise ValueError(f"{spec.id}: the domain half-length b must exceed the target radius a")
        if v["searchers"] < 1 or v["searchers"] != int(v["searchers"]):
            raise ValueError(f"{spec.id}: the number of searchers must be a positive whole number")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return self._values(params, rule)

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("share of searchers that found the target", "mean time so far of searchers done")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = int(c["searchers"])
        rng = generator(state.seed)
        state.data.update(rng=rng, x=rng.uniform(-c["half_length"], c["half_length"], n),
                          t=np.zeros(n), alive=np.arange(n), done=np.zeros(n, bool), phase=1)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        done = d["done"]
        return [float(done.mean()), float(d["t"][done].mean()) if done.any() else 0.0]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        rng, x, t, alive = d["rng"], d["x"], d["t"], d["alive"]
        if d["phase"] == 1:
            found = _phase1(x, t, alive, c["tau1"], c["radius"], c["rate"], rng)
            d["done"][alive[found]] = True
            d["alive"] = alive[~found]
            d["phase"] = 2
        else:
            _relocate(x, t, alive, c["tau2"], c["half_length"], c["speed"], rng)
            d["phase"] = 1
        state.time = float(state.step + 1)
        return "absorbed" if d["alive"].size == 0 else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        args = (c["tau1"], c["tau2"], c["radius"], c["half_length"], c["speed"], c["rate"])
        t = d["t"][d["done"]]
        n = t.size
        o1, o2 = intermittent_static_1d_optimum(c["radius"], c["half_length"], c["speed"],
                                                c["rate"])
        return {"searchers": d["t"].size, "found": n,
                "mean_search_time": float(t.mean()) if n else float("nan"),
                "standard_error": float(t.std() / np.sqrt(n)) if n > 1 else float("nan"),
                "mean_search_time_exact": intermittent_static_1d_mean_time(*args),
                "mean_search_time_large_b": intermittent_static_1d_mean_time_large_b(*args),
                "tau1_optimal": o1, "tau2_optimal": o2}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"search_time": d["t"][d["done"]].copy()}


def _phase1(x: NDArray[np.float64], t: NDArray[np.float64], idx: NDArray[np.int64], tau1: float,
            a: float, k: float, rng: np.random.Generator) -> NDArray[np.bool_]:
    """Play one static phase for searchers ``idx``; return which of them found the target
    (their time then stops at the detection)."""
    dur = rng.exponential(tau1, idx.size)
    inside = np.abs(x[idx]) <= a
    hit = np.where(inside, rng.exponential(1.0 / k, idx.size), np.inf)
    found = hit < dur
    t[idx] += np.where(found, hit, dur)
    return found


def _relocate(x: NDArray[np.float64], t: NDArray[np.float64], idx: NDArray[np.int64], tau2: float,
              b: float, v: float, rng: np.random.Generator) -> None:
    dur = rng.exponential(tau2, idx.size)
    sign = np.where(rng.random(idx.size) < 0.5, -1.0, 1.0)
    x[idx] = (x[idx] + sign * v * dur + b) % (2 * b) - b
    t[idx] += dur
