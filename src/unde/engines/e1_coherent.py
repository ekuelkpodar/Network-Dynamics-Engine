"""Engine E1, the coherent-noise model (Newman, Sneppen 1996).

Executes :class:`~unde.spec.CoherentNoiseRule`; there is no given network.
N agents each hold M thresholds in [0, 1).  At every step (1) a fixed
fraction f of the agents, picked at random, get new thresholds drawn
uniformly from [0, 1); (2) M stress levels are drawn, one for each type of
stress, and every agent with a threshold below the stress of its type gets
all M thresholds renewed.  The number of agents renewed in (2) is the
avalanche size s.  With M = 1 this is the source's model of Sec. I; M > 1 is
its many-stress version of Sec. IV.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import CoherentNoiseRule, ModelSpec
from .base import Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState


@njit(cache=True)
def stress(rng, sigma, gauss):  # type: ignore[no-untyped-def]
    """One stress level: density exp(-eta/sigma)/sigma, or proportional to
    exp(-(eta/sigma)^2) on eta >= 0 when gauss."""
    if gauss:
        u1 = 1.0 - uniform(rng)
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * uniform(rng))
        return abs(z) * sigma / math.sqrt(2.0)
    return -sigma * math.log(1.0 - uniform(rng))


@njit(cache=True)
def coherent_step(x, perm, n_renew, sigma, gauss, eta, rng):  # type: ignore[no-untyped-def]
    """One step on thresholds x (N by M); returns the avalanche size."""
    n, m = x.shape
    for i in range(n_renew):
        j = i + randint(rng, n - i)
        a = perm[i]
        perm[i] = perm[j]
        perm[j] = a
        for k in range(m):
            x[perm[i], k] = uniform(rng)
    for k in range(m):
        eta[k] = stress(rng, sigma, gauss)
    s = 0
    for i in range(n):
        hit = False
        for k in range(m):
            if x[i, k] < eta[k]:
                hit = True
                break
        if hit:
            s += 1
            for k in range(m):
                x[i, k] = uniform(rng)
    return s


class CoherentNoiseEngine(SteppedEngine):
    """Engine E1 for the coherent-noise model (see the module docstring)."""

    code = "E1"
    default_max_steps = 10_000
    substrate_kinds = ("none",)
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, CoherentNoiseRule)
        for name, low in ((rule.agents_param, 1), (rule.types_param, 1)):
            v = float(params[name])
            if v != int(v) or v < low:
                raise ValueError(f"{spec.id}: {name} must be a whole number, at least {low}")
        if not 0.0 <= float(params[rule.renewal_param]) <= 1.0:
            raise ValueError(f"{spec.id}: {rule.renewal_param} must be between 0 and 1")
        if not float(params[rule.stress_param]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.stress_param} must be positive")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, CoherentNoiseRule)
        n = int(float(params[rule.agents_param]))
        return {"n": n, "m": int(float(params[rule.types_param])),
                "n_renew": round(float(params[rule.renewal_param]) * n),
                "sigma": float(params[rule.stress_param]), "gauss": rule.stress == "gaussian"}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("avalanche size", "mean threshold", "lowest threshold")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = seed_state(np.uint64(state.seed))
        x = np.empty((c["n"], c["m"]), np.float64)
        _fill(x, rng)
        state.data.update(rng=rng, x=x, perm=np.arange(c["n"], dtype=np.int64),
                          eta=np.zeros(c["m"]), s=0, sizes=[])

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        mean, low = _summary(d["x"])
        return [float(d["s"]), float(mean), float(low)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        s = int(coherent_step(d["x"], d["perm"], c["n_renew"], c["sigma"], c["gauss"], d["eta"], d["rng"]))
        d["s"] = s
        d["sizes"].append(s)
        state.time += 1.0
        return None

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"threshold": state.data["x"].min(axis=1).copy()}

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        sizes = np.asarray(state.data["sizes"], np.int64)
        return {"steps": int(sizes.size), "mean_avalanche": float(sizes.mean()) if sizes.size else 0.0,
                "largest_avalanche": int(sizes.max()) if sizes.size else 0,
                "mean_threshold": float(state.data["x"].mean())}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"avalanche": np.asarray(state.data["sizes"], np.int64)}


@njit(cache=True)
def _fill(x, rng):  # type: ignore[no-untyped-def]
    n, m = x.shape
    for i in range(n):
        for k in range(m):
            x[i, k] = uniform(rng)


@njit(cache=True)
def _summary(x):  # type: ignore[no-untyped-def]
    """Mean of all thresholds and the lowest one."""
    n, m = x.shape
    total = 0.0
    low = 1.0
    for i in range(n):
        for k in range(m):
            total += x[i, k]
            if x[i, k] < low:
                low = x[i, k]
    return total / (n * m), low
