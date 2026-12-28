"""Engine E9, the noisy sample-space-reducing (SSR) process (B. Corominas-Murtra,
R. Hanel and S. Thurner, 'Understanding scaling through history-dependent
processes with collapsing sample space', PNAS 112 (2015) 5348-5353).

Executes :class:`~unde.spec.SampleSpaceReducingRule`.  The states are
1..N, like the steps of a staircase or the faces of ever smaller dice.  From
state j > 1 the process moves, with probability lambda, to a state drawn
evenly from 1..j-1 (the SSR step phi: the sample space shrinks) and
otherwise to a state drawn evenly from all of 1..N (phi_R).  From state 1
it restarts evenly on 1..N.  These are the transition probabilities of the
paper's Eq. 4; Eq. 2 writes the mixture as Phi(lambda) = lambda phi +
(1 - lambda) phi_R.

The run counts visits to each state over ``restarts`` restarts (a restart
is each visit to state 1, the paper's M), recorded at log-spaced points.
The pure process (lambda = 1) visits state i with probability 1/i (Zipf's
law, Eq. 1); with noise the rank distribution is i^-lambda (Eq. 6).
"""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SampleSpaceReducingRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("states", "mixing", "restarts", "steps")


@numba.njit(cache=True)
def _seed(seed: int) -> None:
    np.random.seed(seed)  # noqa: NPY002  (numba's generator)


@numba.njit(cache=True)
def run_restarts(visits: NDArray[np.int64], state: int, lam: float, restarts: int) -> tuple[int, int]:
    """Advance the chain from ``state`` until ``restarts`` more visits to state 1; ``visits``
    (index i - 1 for state i) is updated in place.  Returns (state, steps taken)."""
    n = visits.size
    done = 0
    steps = 0
    while done < restarts:
        if state == 1 or np.random.random() >= lam:  # noqa: NPY002  (numba's generator)
            state = np.random.randint(1, n + 1)  # noqa: NPY002  (numba's generator)
        else:
            state = np.random.randint(1, state)  # noqa: NPY002  (numba's generator)
        visits[state - 1] += 1
        steps += 1
        if state == 1:
            done += 1
    return state, steps


def rank_exponent(visits: NDArray[Any], low: int = 10, high_share: float = 0.5) -> float:
    """Least-squares slope of log visits against log state, over states ``low`` to
    ``high_share`` N (the straight part of Fig. 3A), sign flipped: the fitted lambda."""
    n = visits.size
    i = np.arange(1, n + 1)
    sel = (i >= low) & (i <= max(low + 2, int(high_share * n))) & (visits > 0)
    if np.count_nonzero(sel) < 3:
        return float("nan")
    return float(-np.polyfit(np.log(i[sel]), np.log(visits[sel]), 1)[0])


class SampleSpaceReducingEngine(SteppedEngine):
    """Engine E9 for the noisy SSR process (see the module docstring)."""

    code = "E9"
    default_max_steps = 100_000
    time_label = "Restarts"
    substrate_kinds = ("none",)

    def _values(self, params: dict[str, Any], rule: SampleSpaceReducingRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SampleSpaceReducingRule)
        v = self._values(params, rule)
        for name in ("states", "restarts", "steps"):
            if v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number")
        if v["states"] < 2:
            raise ValueError(f"{spec.id}: the process needs at least two states")
        if not 0.0 <= v["mixing"] <= 1.0:
            raise ValueError(f"{spec.id}: the mixing ratio lambda must lie in [0, 1]")
        if v["restarts"] < 1 or v["steps"] < 1:
            raise ValueError(f"{spec.id}: at least one restart and one recording point")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return self._values(params, rule)

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("steps taken", "share of visits to state 1", "fitted rank exponent")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        restarts = int(c["restarts"])
        marks = np.unique(np.round(np.geomspace(1, restarts, int(c["steps"]))).astype(np.int64))
        _seed(int(state.seed) % (2 ** 32))
        n = int(c["states"])
        state.data.update(visits=np.zeros(n, np.int64), marks=marks, done=0, walk_steps=0,
                          current=1)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        visits = d["visits"]
        total = int(visits.sum())
        fit = rank_exponent(visits) if total and visits.size >= 30 else float("nan")
        return [float(d["walk_steps"]), visits[0] / max(total, 1), fit]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        target = int(d["marks"][state.step])
        lam = float(state.compiled.data["mixing"])
        d["current"], taken = run_restarts(d["visits"], int(d["current"]), lam, target - d["done"])
        d["walk_steps"] += int(taken)
        d["done"] = target
        state.time = float(target)
        return "absorbed" if state.step + 1 >= d["marks"].size else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        visits = d["visits"]
        out: dict[str, Any] = {"states": visits.size, "restarts": d["done"],
                               "steps": d["walk_steps"],
                               "mean_steps_per_restart": d["walk_steps"] / max(d["done"], 1)}
        if visits.size >= 30:
            out["rank_exponent_fit"] = rank_exponent(visits)
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        visits = state.data["visits"]
        return {"state": np.arange(1, visits.size + 1, dtype=np.int64), "visits": visits.copy()}
