"""Engine E5, the ``intensity-recursion`` rule kind
(:class:`~unde.spec.IntensityRecursionRule`): the expected event rate of a
self-exciting process that is driven from outside, in whole time steps.

The rate at step t is the outside drive of that step plus the rates of all
earlier steps, each weighted by a power-law kernel of the lag:

    xi[t] = drive[t] + sum over lags 1..t of kernel[lag] * xi[t - lag],
    kernel[lag] = scale * (lag + cutoff)^-(1 + exponent).

Nothing is random: the recursion is the expectation of a Hawkes process over
its event history (Rizoiu et al. 2017, Theorem 2.1, in the discrete form of
their Eq. 4).  One step of the engine is one time step.  The sum over the
whole history makes step t cost t multiplications, so a run holds at most
``history_limit`` steps and ends with "size-limit" beyond that, as it does
when the rate no longer fits a floating-point number.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import IntensityRecursionRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

Floats = NDArray[np.float64]

#: number of time steps over which the source sums the impulse response (Sec. 2.5)
RESPONSE_STEPS = 10_000


def power_kernel(lags: Any, scale: float, cutoff: float, exponent: float) -> Floats:
    """scale * (lag + cutoff)^-(1 + exponent) at the given lags."""
    return np.asarray(scale * (np.asarray(lags, np.float64) + cutoff) ** (-(1.0 + exponent)), np.float64)


def convolve_history(drive: Floats, kernel: Floats) -> Floats:
    """The solution xi of xi[t] = drive[t] + sum over lags 1..t of
    kernel[lag - 1] * xi[t - lag], for t = 0 .. len(drive) - 1.  ``kernel``
    holds the lags 1, 2, ... and must be at least len(drive) - 1 long.  Values
    that overflow become infinite."""
    n = drive.size
    xi = np.zeros(n, np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(n):
            # xi[t - 1], xi[t - 2], ..., xi[0] against the lags 1, 2, ..., t
            xi[t] = drive[t] + (float(np.dot(xi[:t][::-1], kernel[:t])) if t else 0.0)
            if not math.isfinite(xi[t]):
                xi[t:] = math.inf
                break
    return xi


def impulse_response(steps: int, scale: float, cutoff: float, exponent: float) -> Floats:
    """The response to one unit of drive at step 0, for ``steps`` time steps."""
    drive = np.zeros(int(steps), np.float64)
    drive[0] = 1.0
    return convolve_history(drive, power_kernel(np.arange(1, max(int(steps), 2)), scale, cutoff, exponent))


class IntensityRecursionEngine(SteppedEngine):
    """Engine E5 for the expected rate of a driven self-exciting process (see
    the module docstring)."""

    code = "E5"
    #: the source follows each item for 120 days; a run has no end of its own
    default_max_steps = 120
    time_label = "Step"
    substrate_kinds = ("none",)
    #: a run ends with "size-limit" rather than hold more time steps than this
    history_limit = 100_000
    #: a rate above this ends the run with "size-limit"
    _RATE_LIMIT = 1e300

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, IntensityRecursionRule)
        for name in (rule.kernel_cutoff, rule.kernel_exponent):
            if float(params[name]) <= 0.0:
                raise ValueError(f"{spec.id}: the parameter {name} must be greater than 0")
        for name in (rule.sensitivity, rule.kernel_scale, rule.shock, rule.background):
            if float(params[name]) < 0.0:
                raise ValueError(f"{spec.id}: the parameter {name} must not be negative")
        if np.asarray(params[rule.promotion], np.float64).size > self.history_limit:
            raise ValueError(f"{spec.id}: {rule.promotion} holds more than {self.history_limit} steps")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, IntensityRecursionRule)
        scale, cutoff, exponent = (float(params[x]) for x in (rule.kernel_scale, rule.kernel_cutoff,
                                                              rule.kernel_exponent))
        response = float(impulse_response(RESPONSE_STEPS, scale, cutoff, exponent).sum())
        return {"mu": float(params[rule.sensitivity]), "scale": scale, "cutoff": cutoff,
                "exponent": exponent, "shock": float(params[rule.shock]),
                "background": float(params[rule.background]),
                "promotion": np.atleast_1d(np.asarray(params[rule.promotion], np.float64)),
                "response": response,
                "branching": scale / (exponent * cutoff ** exponent)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("intensity", "from outside", "from earlier steps", "total so far")

    def _drive(self, state: SteppedState, t: int) -> float:
        c = state.compiled.data
        seen = float(c["promotion"][t]) if t < c["promotion"].size else 0.0
        return float((c["shock"] if t == 0 else c["background"]) + c["mu"] * seen)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        first = self._drive(state, 0)
        size = 256
        xi = np.zeros(size, np.float64)
        xi[0] = first
        state.data.update(xi=xi, kernel=power_kernel(np.arange(1, size + 1), c["scale"], c["cutoff"],
                                                     c["exponent"]),
                          outside=first, inside=0.0, total=first, outside_total=first)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(d["xi"][int(state.time)]), float(d["outside"]), float(d["inside"]), float(d["total"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        t = int(state.time) + 1
        if t >= self.history_limit:
            return "size-limit"
        if t >= d["xi"].size:
            size = min(2 * d["xi"].size, self.history_limit)
            d["xi"] = np.concatenate([d["xi"], np.zeros(size - d["xi"].size, np.float64)])
            d["kernel"] = power_kernel(np.arange(1, size + 1), c["scale"], c["cutoff"], c["exponent"])
        outside = self._drive(state, t)
        inside = float(np.dot(d["xi"][:t][::-1], d["kernel"][:t]))
        value = outside + inside
        if not value <= self._RATE_LIMIT or not d["total"] + value <= self._RATE_LIMIT:
            return "size-limit"
        d["xi"][t] = value
        d["outside"], d["inside"] = outside, inside
        d["total"] += value
        d["outside_total"] += outside
        state.time = float(t)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        return {"final_intensity": float(d["xi"][int(state.time)]), "total": float(d["total"]),
                "total_from_outside": float(d["outside_total"]), "steps": int(state.time),
                "endogenous_response": c["response"], "branching_factor": c["branching"]}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return max(1, self.default_max_steps // n_frames)
