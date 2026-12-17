"""Engine E9, one individual that explores new locations and returns to old ones.

Executes :class:`~unde.spec.ExplorationReturnRule`.  There is no network: the
individual moves in the plane and builds its own set of locations.

The individual starts at the origin, which counts as visited once.  It waits
for a time Δt drawn from the density β Δt^-(1 + β) (Δt >= 1) and then moves.
With S locations known,

* with probability ρ S^-γ it explores: it jumps a distance Δr drawn from the
  density α Δr^-(1 + α) (Δr >= 1) in a uniformly random direction from where
  it is, and the place where it lands becomes location S + 1;
* otherwise it returns: it goes to a known location chosen with probability
  equal to that location's share of all visits so far (the location where it
  is included).

Every move counts as one visit to the location where it ends.  The time axis
is the time elapsed; the engine records after every move up to 100 moves and
then at move numbers that grow by 5 per cent.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ExplorationReturnRule, ModelSpec
from .base import Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState

#: moves recorded one by one before the recorded move numbers start to grow
_DENSE = 100
#: growth of the recorded move numbers after that
_GROWTH = 1.05
#: numbers kept in the counter array: moves, locations, current location, explorations
_MOVES, _PLACES, _HERE, _EXPLORED = 0, 1, 2, 3
#: most moves one run makes (an engineering limit, not from the source: the
#: recorded move numbers grow geometrically with the step, so a step limit a
#: little above the default would otherwise ask for more memory than there is)
MOST_MOVES = 10_000_000
#: numbers kept in the clock array: time now, time of the next move, sum of x, of y, of x^2 + y^2 over visits
_NOW, _NEXT, _SX, _SY, _SQ = 0, 1, 2, 3, 4


def moves_after(step: int) -> int:
    """Number of moves made when ``step`` steps of the engine are complete."""
    if step <= _DENSE:
        return step
    return max(step, int(_DENSE * _GROWTH ** (step - _DENSE)))


@njit(cache=True, nogil=True)
def pareto(rng, exponent):  # type: ignore[no-untyped-def]
    """A draw from the density ``exponent`` x^-(1 + ``exponent``) on x >= 1."""
    return (1.0 - uniform(rng)) ** (-1.0 / exponent)


@njit(cache=True, nogil=True)
def move(target, until, rho, gamma, jump, wait, rng, x, y, visits, history, counters, clock):  # type: ignore[no-untyped-def]
    """Make moves until ``target`` moves have been made in all or the next move
    would come after the time ``until``.

    ``x``, ``y`` and ``visits`` describe the known locations, ``history[m]`` is
    the location after ``m`` moves; all must have room for ``target`` moves.
    Returns True if the time limit stopped the moves.
    """
    while counters[_MOVES] < target:
        if clock[_NEXT] > until:
            clock[_NOW] = until
            return True
        clock[_NOW] = clock[_NEXT]
        places = counters[_PLACES]
        here = counters[_HERE]
        if uniform(rng) < rho * places ** (-gamma):
            distance = pareto(rng, jump)
            angle = 2.0 * math.pi * uniform(rng)
            x[places] = x[here] + distance * math.cos(angle)
            y[places] = y[here] + distance * math.sin(angle)
            visits[places] = 0
            here = places
            counters[_PLACES] = places + 1
            counters[_EXPLORED] += 1
        else:
            # a uniformly drawn earlier visit: its location has probability visits / all visits
            here = history[randint(rng, counters[_MOVES] + 1)]
        visits[here] += 1
        counters[_MOVES] += 1
        history[counters[_MOVES]] = here
        counters[_HERE] = here
        clock[_SX] += x[here]
        clock[_SY] += y[here]
        clock[_SQ] += x[here] * x[here] + y[here] * y[here]
        clock[_NEXT] = clock[_NOW] + pareto(rng, wait)
    return False


class ExplorationReturnEngine(SteppedEngine):
    """Engine E9 for :class:`~unde.spec.ExplorationReturnRule` (see the module docstring)."""

    code = "E9"
    #: 289 steps are 10^6 moves
    default_max_steps = 289
    time_label = "Time"
    substrate_kinds = ("none",)
    threaded = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ExplorationReturnRule)
        if not 0.0 < float(params[rule.rho]) <= 1.0:
            raise ValueError(f"{spec.id}: {rule.rho} must be above 0 and at most 1 (it is the "
                             "probability that the first move explores)")
        if float(params[rule.gamma]) < 0.0:
            raise ValueError(f"{spec.id}: {rule.gamma} must not be negative")
        for name in (rule.jump_exponent, rule.wait_exponent):
            if not float(params[name]) > 0.0:
                raise ValueError(f"{spec.id}: {name} must be greater than 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ExplorationReturnRule)
        return {"rho": float(params[rule.rho]), "gamma": float(params[rule.gamma]),
                "jump": float(params[rule.jump_exponent]), "wait": float(params[rule.wait_exponent])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("distinct locations visited", "moves made", "distance from the first location",
                "radius of gyration")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = seed_state(np.uint64(state.seed))
        size = 256
        visits = np.zeros(size, np.int64)
        visits[0] = 1
        counters = np.zeros(4, np.int64)
        counters[_PLACES] = 1
        clock = np.zeros(5, np.float64)
        clock[_NEXT] = pareto(rng, c["wait"])
        state.data.update(rng=rng, x=np.zeros(size), y=np.zeros(size), visits=visits,
                          history=np.zeros(size, np.int64), counters=counters, clock=clock)

    def _radius(self, state: SteppedState) -> float:
        d = state.data
        count = float(d["counters"][_MOVES] + 1)
        cx, cy = d["clock"][_SX] / count, d["clock"][_SY] / count
        return math.sqrt(max(0.0, d["clock"][_SQ] / count - cx * cx - cy * cy))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        here = int(d["counters"][_HERE])
        return [float(d["counters"][_PLACES]), float(d["counters"][_MOVES]),
                math.hypot(d["x"][here], d["y"][here]), self._radius(state)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        target = moves_after(state.step + 1)
        if target > MOST_MOVES:
            return "size-limit"
        if target + 1 > d["history"].size:
            size = max(2 * d["history"].size, target + 1)
            for name in ("x", "y", "visits", "history"):
                wider = np.zeros(size, d[name].dtype)
                wider[: d[name].size] = d[name]
                d[name] = wider
        until = math.inf if stop.max_time is None else float(stop.max_time)
        move(target, until, c["rho"], c["gamma"], c["jump"], c["wait"], d["rng"], d["x"], d["y"],
             d["visits"], d["history"], d["counters"], d["clock"])
        state.time = float(d["clock"][_NOW])
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        k = d["counters"]
        places = int(k[_PLACES])
        here = int(k[_HERE])
        visits = d["visits"][:places]
        return {"moves": int(k[_MOVES]), "distinct_locations": places, "time": float(d["clock"][_NOW]),
                "explorations": int(k[_EXPLORED]),
                "share_of_visits_to_most_visited": float(visits.max() / (k[_MOVES] + 1.0)),
                "distance_from_first_location": math.hypot(d["x"][here], d["y"][here]),
                "radius_of_gyration": self._radius(state)}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        places = int(d["counters"][_PLACES])
        return {"location_x": d["x"][:places].copy(), "location_y": d["y"][:places].copy(),
                "location_visits": d["visits"][:places].copy()}
