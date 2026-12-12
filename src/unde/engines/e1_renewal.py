"""Engine E1, contagion with non-exponential waiting times: an infected node
tries to infect each neighbour at times that form a renewal process.

Executes :class:`~unde.spec.RenewalContagionRule` specs on an undirected,
unweighted :class:`~unde.substrates.static.StaticGraph`, in continuous time
and exactly, event by event (Van Mieghem and van de Bovenkamp 2013).

Every node is susceptible or infected.

* When a node becomes infected it draws the time until it is cured from an
  exponential distribution with the curing rate.
* At the same moment it starts, on each of its links separately, a sequence
  of infection attempts.  The time from the infection to the first attempt
  and the times between later attempts are independent draws from a Weibull
  distribution with shape ``alpha`` whose mean is 1 / (infection rate).  An
  attempt infects the neighbour if it is susceptible at that moment and does
  nothing otherwise.  The attempts stop when the node is cured.
* When the only infected node is cured, that same node is infected again at
  once (the source's device to keep the infection in the network): it draws
  a new curing time and starts new sequences of attempts.

With shape 1 the Weibull distribution is the exponential one and the process
is the usual Markovian SIS process (with the same device).

The pending events (one cure per infected node, at most one attempt per
directed link) are kept in a binary heap.  A run is cut into steps of one
unit of time; the engine records the number of infected nodes at the end of
every step and the exact time integral of that number over the step.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..analytic_epidemic2 import weibull_scale
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, RenewalContagionRule
from .base import Compiled
from .rng import seed_state, uniform
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

# positions in the array of running totals
_AREA, _ATTEMPTS, _INFECTIONS, _CURES, _RESTARTS, _WAITED, _NOW, _INFECTED = range(8)


@njit(cache=True, nogil=True)
def _push(when, what, size, t, item):  # type: ignore[no-untyped-def]
    i = size[0]
    size[0] += 1
    while i > 0:
        parent = (i - 1) // 2
        if when[parent] <= t:
            break
        when[i] = when[parent]
        what[i] = what[parent]
        i = parent
    when[i] = t
    what[i] = item


@njit(cache=True, nogil=True)
def _pop(when, what, size):  # type: ignore[no-untyped-def]
    item = what[0]
    size[0] -= 1
    n = size[0]
    if n > 0:
        last_t, last_item = when[n], what[n]
        i = 0
        while True:
            child = 2 * i + 1
            if child >= n:
                break
            if child + 1 < n and when[child + 1] < when[child]:
                child += 1
            if when[child] >= last_t:
                break
            when[i] = when[child]
            what[i] = what[child]
            i = child
        when[i] = last_t
        what[i] = last_item
    return item


@njit(cache=True, nogil=True)
def weibull(rng, shape, scale):  # type: ignore[no-untyped-def]
    """A Weibull variate: scale x (-ln U)^(1/shape)."""
    return scale * (-math.log(1.0 - uniform(rng))) ** (1.0 / shape)


@njit(cache=True, nogil=True)
def _infect(node, t, indptr, infected, cure, when, what, size, rng, shape, scale, curing):  # type: ignore[no-untyped-def]
    """Node ``node`` becomes infected at time ``t``: schedule its cure and the
    first attempt on every link that comes before the cure."""
    n = indptr.shape[0] - 1
    infected[node] = 1
    end = t - math.log(1.0 - uniform(rng)) / curing
    cure[node] = end
    _push(when, what, size, end, node)
    for e in range(indptr[node], indptr[node + 1]):
        first = t + weibull(rng, shape, scale)
        if first < end:
            _push(when, what, size, first, n + e)


@njit(cache=True, nogil=True)
def start(nodes, indptr, infected, cure, when, what, size, rng, shape, scale, curing, totals):  # type: ignore[no-untyped-def]
    """Infect the starting nodes at time 0."""
    for k in range(nodes.shape[0]):
        _infect(nodes[k], 0.0, indptr, infected, cure, when, what, size, rng, shape, scale, curing)
    totals[_INFECTED] = nodes.shape[0]


@njit(cache=True, nogil=True)
def run_until(t_end, indptr, indices, source, infected, cure, last, when, what, size, rng, shape, scale,  # type: ignore[no-untyped-def]
              curing, totals):
    """Process all events up to time ``t_end``.

    ``totals`` holds the running totals: the time integral of the number of
    infected nodes, the attempts made, the infections caused, the cures, the
    re-infections of the last infected node, the sum of the waiting times that
    ended in an attempt, the current time and the number of infected nodes.
    ``last[e]`` is the time at which the sequence of attempts on directed link
    ``e`` was started or last made an attempt.
    """
    n = indptr.shape[0] - 1
    t = totals[_NOW]
    while size[0] > 0 and when[0] <= t_end:
        now = when[0]
        item = _pop(when, what, size)
        totals[_AREA] += totals[_INFECTED] * (now - t)
        t = now
        if item < n:
            totals[_CURES] += 1
            if totals[_INFECTED] == 1:
                totals[_RESTARTS] += 1
                for e in range(indptr[item], indptr[item + 1]):
                    last[e] = t
                _infect(item, t, indptr, infected, cure, when, what, size, rng, shape, scale, curing)
            else:
                infected[item] = 0
                totals[_INFECTED] -= 1
        else:
            e = item - n
            node, target = source[e], indices[e]
            totals[_ATTEMPTS] += 1
            totals[_WAITED] += t - last[e]
            last[e] = t
            if infected[target] == 0:
                for f in range(indptr[target], indptr[target + 1]):
                    last[f] = t
                _infect(target, t, indptr, infected, cure, when, what, size, rng, shape, scale, curing)
                totals[_INFECTED] += 1
                totals[_INFECTIONS] += 1
            following = t + weibull(rng, shape, scale)
            if following < cure[node]:
                _push(when, what, size, following, item)
    totals[_AREA] += totals[_INFECTED] * (t_end - t)
    totals[_NOW] = t_end


class RenewalContagionEngine(SteppedEngine):
    """Engine E1 for contagion with Weibull times between infection attempts."""

    code = "E1"
    default_max_steps = 10_000_000
    time_label = "Time"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")
    needs_max_time = True
    threaded = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, RenewalContagionRule)
        for name in (rule.infection_rate, rule.shape, rule.recovery_rate):
            if not float(params[name]) > 0.0:
                raise ValueError(f"{spec.id}: {name} must be positive")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, RenewalContagionRule)
        if graph.n_nodes < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights")
        indptr = np.asarray(graph.indptr, np.int64)
        shape = float(params[rule.shape])
        return {"indptr": indptr, "indices": np.asarray(graph.indices, np.int64),
                "source": np.repeat(np.arange(graph.n_nodes, dtype=np.int64), np.diff(indptr)),
                "shape": shape, "scale": weibull_scale(float(params[rule.infection_rate]), shape),
                "curing": float(params[rule.recovery_rate])}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, RenewalContagionRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return self.states(compiled)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n, m = state.compiled.graph.n_nodes, c["indices"].size
        nodes = choose_nodes(init, n, generator(state.seed))
        if not nodes.size:
            raise ValueError("at least one node must be infected at the start")
        d = state.data
        d.update(rng=seed_state(np.uint64(state.seed)), infected=np.zeros(n, np.int8), cure=np.zeros(n),
                 last=np.zeros(m), when=np.empty(n + m + 1), what=np.empty(n + m + 1, np.int64),
                 size=np.zeros(1, np.int64), totals=np.zeros(8), areas=[0.0])
        start(nodes, c["indptr"], d["infected"], d["cure"], d["when"], d["what"], d["size"], d["rng"],
              c["shape"], c["scale"], c["curing"], d["totals"])
        state.codes = d["infected"].copy()

    def _row(self, state: SteppedState) -> list[float]:
        k = float(state.data["totals"][_INFECTED])
        return [state.compiled.graph.n_nodes - k, k]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        end = state.time + 1.0
        if stop.max_time is not None:
            end = min(end, float(stop.max_time))
        run_until(end, c["indptr"], c["indices"], c["source"], d["infected"], d["cure"], d["last"],
                  d["when"], d["what"], d["size"], d["rng"], c["shape"], c["scale"], c["curing"], d["totals"])
        d["areas"].append(float(d["totals"][_AREA]))
        state.codes = d["infected"].copy()
        state.time = end
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        n = state.compiled.graph.n_nodes
        k = d["totals"]
        times, areas = state.times, d["areas"]
        half = (len(times) - 1) // 2
        span = times[-1] - times[half]
        nan = float("nan")
        return {"n_nodes": int(n), "duration": float(state.time),
                "final_infected_fraction": float(k[_INFECTED] / n),
                "mean_infected_fraction": float(k[_AREA] / (n * state.time)) if state.time > 0 else nan,
                # time average over the second half of the run
                "late_mean_infected_fraction": float((areas[-1] - areas[half]) / (n * span)) if span > 0 else nan,
                "infection_attempts": int(k[_ATTEMPTS]), "infections": int(k[_INFECTIONS]),
                "cures": int(k[_CURES]), "restarts": int(k[_RESTARTS]),
                "mean_time_before_attempt": float(k[_WAITED] / k[_ATTEMPTS]) if k[_ATTEMPTS] else nan}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"final_state": state.data["infected"].copy()}
