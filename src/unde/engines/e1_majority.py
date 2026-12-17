"""Engine E1, the 3-state approximate majority protocol (Angluin, Aspnes,
Eisenstat, Distrib. Comput. 21, 87 (2008)).

Executes :class:`~unde.spec.ApproximateMajorityRule` in a well-mixed
population (every ordered pair of distinct agents is equally likely to
interact).  States x, y and b (blank); the transition table of Section 3,
rows the initiator and columns the responder:

====  ======  ======  ======
      x       b       y
====  ======  ======  ======
x     (x, x)  (x, x)  (x, b)
b     (b, x)  (b, b)  (b, y)
y     (y, b)  (y, y)  (y, y)
====  ======  ======  ======

Byzantine agents (Section 7) are added on top of the n ordinary agents;
here they always act as initiators in state y and never change (the
source allows any behaviour; this one pushes against an x majority).

The population is tracked by its counts.  One step is n interactions (one
unit of the source's parallel time); the run stops at the first
interaction after which all n ordinary agents are x or all are y.  As
Byzantine agents can always pull agents out of consensus, the source
relaxes convergence to reaching the x or y corner; here (chosen) the
corner is reached when at least n - sqrt(n) ordinary agents share a value,
checked after each unit of parallel time.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ApproximateMajorityRule, ModelSpec
from .base import Compiled
from .rng import randint, seed_state
from .stepped import SteppedEngine, SteppedState

X, B, Y, Z = 0, 1, 2, 3


@njit(cache=True)
def interact(counts, n, steps, rng):  # type: ignore[no-untyped-def]
    """Make up to ``steps`` interactions; counts = [x, b, y, z].  Returns
    the number made (fewer if all n ordinary agents agree first)."""
    total = counts[0] + counts[1] + counts[2] + counts[3]
    for s in range(steps):
        if counts[X] == n or counts[Y] == n:
            return s
        r = randint(rng, total)
        i = 0
        while r >= counts[i]:
            r -= counts[i]
            i += 1
        r = randint(rng, total - 1)
        j = 0
        while True:
            c = counts[j] - (1 if j == i else 0)
            if r < c:
                break
            r -= c
            j += 1
        a = Y if i == Z else i
        if a == X and j == B:
            counts[B] -= 1
            counts[X] += 1
        elif a == X and j == Y:
            counts[Y] -= 1
            counts[B] += 1
        elif a == Y and j == B:
            counts[B] -= 1
            counts[Y] += 1
        elif a == Y and j == X:
            counts[X] -= 1
            counts[B] += 1
    return steps


class ApproximateMajorityEngine(SteppedEngine):
    """Engine E1 for approximate majority (see the module docstring)."""

    code = "E1"
    default_max_steps = 10_000
    substrate_kinds = ("none",)
    time_label = "Parallel time"
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ApproximateMajorityRule)
        vals = {}
        for name in (rule.agents_param, rule.x_param, rule.y_param, rule.byzantine_param):
            x = float(params[name])
            if x != int(x) or x < 0:
                raise ValueError(f"{spec.id}: {name} must be a whole number, at least 0")
            vals[name] = int(x)
        if vals[rule.agents_param] < 2:
            raise ValueError(f"{spec.id}: {rule.agents_param} must be at least 2")
        if vals[rule.x_param] + vals[rule.y_param] > vals[rule.agents_param]:
            raise ValueError(f"{spec.id}: more x and y agents than agents")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ApproximateMajorityRule)
        n, x, y = (int(float(params[p])) for p in (rule.agents_param, rule.x_param, rule.y_param))
        return {"n": n, "x": x, "y": y, "z": int(float(params[rule.byzantine_param]))}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("x", "blank", "y")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        counts = np.array([c["x"], c["n"] - c["x"] - c["y"], c["y"], c["z"]], np.int64)
        state.data.update(rng=seed_state(np.uint64(state.seed)), counts=counts, interactions=0,
                          x0=c["x"], y0=c["y"], corner_at=-1.0, corner_value=0, low_after=-1)

    def _row(self, state: SteppedState) -> list[float]:
        k = state.data["counts"]
        return [float(k[X]), float(k[B]), float(k[Y])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d, n = state.data, state.compiled.data["n"]
        made = int(interact(d["counts"], n, n, d["rng"]))
        d["interactions"] += made
        state.time = d["interactions"] / n
        k = d["counts"]
        near = n - np.sqrt(n)
        if d["corner_at"] < 0 and max(k[X], k[Y]) >= near:
            d["corner_at"], d["corner_value"] = state.time, (1 if k[X] >= near else -1)
            d["low_after"] = int(k[X] if k[X] >= near else k[Y])
        elif d["corner_at"] >= 0:
            d["low_after"] = min(d["low_after"], int(k[X] if d["corner_value"] == 1 else k[Y]))
        return "absorbed" if k[X] == n or k[Y] == n else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d, n = state.data, state.compiled.data["n"]
        k = d["counts"]
        done = bool(k[X] == n or k[Y] == n)
        winner = 1 if k[X] == n else (-1 if k[Y] == n else 0)
        major = int(np.sign(d["x0"] - d["y0"]))
        return {"interactions": int(d["interactions"]), "parallel_time": d["interactions"] / n,
                "converged": done, "winner": winner,
                "majority_won": bool(done and major != 0 and winner == major),
                "x": int(k[X]), "y": int(k[Y]), "blank": int(k[B]),
                "corner_time": d["corner_at"], "corner_value": d["corner_value"],
                "lowest_after_corner": d["low_after"]}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
