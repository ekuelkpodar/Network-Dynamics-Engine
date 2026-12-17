"""Engine E1, the backgammon model (Ritort 1995).

Executes :class:`~unde.spec.BackgammonRule`; there is no given network.  N
particles occupy N boxes; the energy is H = -2 (number of empty boxes).
Metropolis dynamics: a particle is picked at random and a new box is drawn
uniformly from all N boxes; the move is accepted with probability
min(1, exp(-dE / T)) (at T = 0 only if dE <= 0).  A move that empties a box
lowers the energy by 2 and one that fills an empty box raises it by 2.  One
step is a sweep of N trials.  At T = 0 the run ends when all particles share
one box (the ground state).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import BackgammonRule, ModelSpec
from .base import Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState


@njit(cache=True)
def backgammon_sweep(box, occ, beta, zero_t, rng):  # type: ignore[no-untyped-def]
    """N Metropolis trials; returns the change in the number of empty boxes."""
    n = box.shape[0]
    d_empty = 0
    up = math.exp(-2.0 * beta) if not zero_t else 0.0
    for _ in range(n):
        i = randint(rng, n)
        old = box[i]
        new = randint(rng, n)
        if new == old:
            continue
        de = 0
        if occ[old] == 1:
            de -= 1
        if occ[new] == 0:
            de += 1
        if de > 0 and not uniform(rng) < up:
            continue
        box[i] = new
        occ[old] -= 1
        occ[new] += 1
        if occ[old] == 0:
            d_empty += 1
        if occ[new] == 1:
            d_empty -= 1
    return d_empty


class BackgammonEngine(SteppedEngine):
    """Engine E1 for the backgammon model (see the module docstring)."""

    code = "E1"
    default_max_steps = 10_000
    time_label = "Sweep"
    substrate_kinds = ("none",)
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, BackgammonRule)
        n = float(params[rule.particles_param])
        if n != int(n) or n < 2:
            raise ValueError(f"{spec.id}: {rule.particles_param} must be a whole number, at least 2")
        if not float(params[rule.temperature_param]) >= 0.0:
            raise ValueError(f"{spec.id}: {rule.temperature_param} must not be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, BackgammonRule)
        t = float(params[rule.temperature_param])
        return {"n": int(float(params[rule.particles_param])), "beta": 1.0 / t if t > 0 else 0.0,
                "zero_t": t == 0.0, "ground": rule.start == "ground"}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("energy per particle", "occupied boxes", "largest box")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = c["n"]
        rng = seed_state(np.uint64(state.seed))
        if c["ground"]:
            box = np.zeros(n, np.int64)
        else:
            box = np.array([randint(rng, n) for _ in range(n)], np.int64)
        occ = np.bincount(box, minlength=n).astype(np.int64)
        state.data.update(rng=rng, box=box, occ=occ, empty=int(np.sum(occ == 0)), energy=[])

    def _u(self, state: SteppedState) -> float:
        return -2.0 * float(state.data["empty"]) / int(state.compiled.data["n"])

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [self._u(state), float(state.compiled.data["n"] - d["empty"]), float(d["occ"].max())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        d["empty"] += int(backgammon_sweep(d["box"], d["occ"], c["beta"], c["zero_t"], d["rng"]))
        d["energy"].append(self._u(state))
        state.time = float(state.step + 1)
        if c["zero_t"] and d["empty"] == c["n"] - 1:
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        n = state.compiled.data["n"]
        e = np.asarray(d["energy"])
        return {"sweeps": int(e.size), "energy": self._u(state), "occupied_boxes": n - d["empty"],
                "mean_energy": float(e.mean()) if e.size else self._u(state)}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"energy": np.asarray(state.data["energy"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"box": state.data["box"].copy()}
