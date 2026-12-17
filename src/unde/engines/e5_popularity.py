"""Engine E5, two kinds of point process without a network, each with its own
rule kind.

``delayed-offspring`` (:class:`~unde.spec.DelayedOffspringRule`): an event at
time s with weight n adds rate * n * f(t - s) to the rate of events at later
times t, f being a probability density of delays.  A sum of such terms is the
rate of a superposition of independent Poisson processes, one per earlier
event, and a Poisson process with rate rate * n * f(t - s) is a Poisson number
of points, with mean rate * n, placed at independent delays drawn from f.  So
each event draws its direct successors when it happens and their times wait
in a queue ordered by time; one step of the engine takes the earliest waiting
time and makes it an event.  This is exact, and a run that stops at a time
limit can be continued without bias because the waiting times are already
drawn.  When the rate is multiplied by a factor from some time on, successors
are drawn at the larger of the two rates and each is kept with probability
(rate at its own time) / (larger rate), which thins the Poisson process to
the right rate.

``ageing-attachment`` (:class:`~unde.spec.AgeingAttachmentRule`): a count c
that gains one at rate fitness * (c + m) * P(t), P being the log-normal
density.  On the clock u = Phi((ln t - mu) / sigma), which runs from 0 to 1,
the rate is fitness * (c + m) and constant between events, so the wait to the
next event is exponential on that clock; a wait that passes u = 1 means no
further event ever happens.  This is exact as well.
"""

from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr, ndtri

from .. import analytic_popularity as results
from ..run.config import InitSpec, StopSpec
from ..spec import AgeingAttachmentRule, DelayedOffspringRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

Floats = NDArray[np.float64]


def draw_delays(rng: np.random.Generator, kernel: str, a: float, b: float, size: int) -> Floats:
    """``size`` independent delays.  ``gamma``: mean a, standard deviation b.
    ``plateau-power``: density constant up to a and falling as
    (delay / a)^-(1 + b) beyond; the flat part holds b / (1 + b) of the mass,
    and the rest is a Pareto tail, a * U^(-1 / b) for uniform U."""
    if kernel == "gamma":
        return np.asarray(rng.gamma((a / b) ** 2, b * b / a, size), np.float64)
    u = rng.random(size)
    flat = rng.random(size) < b / (1.0 + b)
    # 1 - u lies in (0, 1], so the power is finite
    return np.asarray(np.where(flat, a * u, a * (1.0 - u) ** (-1.0 / b)), np.float64)


class DelayedOffspringEngine(SteppedEngine):
    """Engine E5 for events that cause later events (see the module docstring)."""

    code = "E5"
    #: a process at or above its critical point may never end; it stops here unless told otherwise
    default_max_steps = 100_000
    time_label = "Time"
    substrate_kinds = ("none",)
    #: a run ends with "size-limit" rather than hold more waiting times than this
    pending_limit = 2_000_000

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, DelayedOffspringRule)
        for name in (rule.kernel_a, rule.kernel_b):
            if float(params[name]) <= 0.0:
                raise ValueError(f"{spec.id}: the parameter {name} must be greater than 0")
        if rule.seeds:
            seeds = float(params[rule.seeds])
            if seeds != int(seeds) or seeds < 1:
                raise ValueError(f"{spec.id}: {rule.seeds} must be a whole number, at least 1")
        if rule.forecast_at and float(params[rule.kernel_b]) == 1.0:
            raise ValueError(f"{spec.id}: the estimate needs {rule.kernel_b} different from 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, DelayedOffspringRule)

        def value(name: str, default: float) -> float:
            return float(params[name]) if name else default

        factor = value(rule.change_factor, 1.0)
        rate = float(params[rule.rate])
        return {
            "rate": rate, "factor": factor, "change_time": value(rule.change_time, math.inf),
            "top_rate": rate * max(1.0, factor), "kernel": rule.kernel,
            "a": float(params[rule.kernel_a]), "b": float(params[rule.kernel_b]),
            "seeds": int(value(rule.seeds, 1.0)), "weighted": bool(rule.weight),
            "first_weight": value(rule.first_weight, 1.0), "weight": value(rule.weight, 1.0),
            "forecast": bool(rule.forecast_at), "forecast_at": value(rule.forecast_at, math.nan),
            "alpha": value(rule.forecast_alpha, 1.0), "gamma": value(rule.forecast_gamma, 1.0),
        }

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("events", "waiting")

    def _spawn(self, state: SteppedState, t: float, weight: float) -> bool:
        """Draw the direct successors of an event at time ``t``; ``False`` if
        they would not fit in the queue."""
        c, d = state.compiled.data, state.data
        rng = d["rng"]
        mean = c["top_rate"] * weight
        if mean <= 0.0:
            return True
        k = int(rng.poisson(mean)) if mean < 1e15 else self.pending_limit + 1
        if k == 0:
            return True
        if len(d["queue"]) + k > self.pending_limit:
            return False
        when = t + draw_delays(rng, c["kernel"], c["a"], c["b"], k)
        if c["factor"] != 1.0:
            late = when >= c["change_time"]
            keep = rng.random(k) * c["top_rate"] < np.where(late, c["rate"] * c["factor"], c["rate"])
            when = when[keep]
        for x in when.tolist():
            heapq.heappush(d["queue"], x)
        return True

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        state.data.update(rng=generator(state.seed), queue=[], times=[0.0] * c["seeds"], n=c["seeds"],
                          overflow=False, forecast=None)
        for _ in range(c["seeds"]):
            if not self._spawn(state, 0.0, c["first_weight"]):
                state.data["overflow"] = True

    def _row(self, state: SteppedState) -> list[float]:
        return [float(state.data["n"]), float(len(state.data["queue"]))]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        queue = d["queue"]
        if d["overflow"]:
            return "size-limit"
        if not queue:
            return "absorbed"
        if stop.max_time is not None and queue[0] >= stop.max_time:
            state.time = float(stop.max_time)
            return "time-limit"
        t = heapq.heappop(queue)
        state.time = t
        d["n"] += 1
        d["times"].append(t)
        if not self._spawn(state, t, c["weight"]):
            d["overflow"] = True
            return "size-limit"
        return None if queue else "absorbed"

    def advance(self, state: SteppedState, stop: StopSpec) -> str:
        why = super().advance(state, stop)
        if why == "time-limit":
            state.stop_reason = None  # may be continued with a later limit
        return why

    def _forecast(self, state: SteppedState) -> tuple[float, float, float]:
        """Events after the first by the observation time, the estimated rate
        and the predicted final number of events after the first; not numbers
        while the run has not reached the observation time."""
        c, d = state.compiled.data, state.data
        cached: tuple[float, float, float] | None = d["forecast"]
        if cached is not None:
            return cached
        at = c["forecast_at"]
        if state.time < at and state.stop_reason != "absorbed":
            return math.nan, math.nan, math.nan
        times = np.asarray(d["times"], np.float64)
        times = times[times <= at]
        weights = np.full(times.size, c["weight"])
        weights[: c["seeds"]] = c["first_weight"]
        p = results.seismic_infectiousness(times, weights, at, c["a"], c["b"])
        final = results.seismic_final_size(times, weights, at, c["weight"], c["a"], c["b"],
                                           alpha=c["alpha"], gamma=c["gamma"], infectiousness=p)
        found = (float(times.size - c["seeds"]), p, final)
        d["forecast"] = found
        return found

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        out: dict[str, Any] = {"n_events": int(d["n"]), "duration": float(d["times"][-1]),
                               "waiting": len(d["queue"])}
        if c["forecast"]:
            seen, p, final = self._forecast(state)
            out.update(reshares=int(d["n"]) - c["seeds"], reshares_at_observation=seen,
                       estimated_infectiousness=p, predicted_reshares=final)
        return out

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"t": np.asarray(state.data["times"], np.float64)}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        c = state.compiled.data
        if c["top_rate"] * c["weight"] >= 1.0:
            return max(1, self.default_max_steps // n_frames)
        expected = c["seeds"] * (1.0 + results.delayed_offspring_final_mean(
            c["top_rate"], c["first_weight"], c["weight"]))
        return max(1, int(expected) // n_frames)


class AgeingAttachmentEngine(SteppedEngine):
    """Engine E5 for a count with reinforcement and log-normal ageing (see the
    module docstring)."""

    code = "E5"
    default_max_steps = 1_000_000
    time_label = "Time"
    substrate_kinds = ("none",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, AgeingAttachmentRule)
        for name in (rule.longevity, rule.attractiveness):
            if float(params[name]) <= 0.0:
                raise ValueError(f"{spec.id}: the parameter {name} must be greater than 0")
        if float(params[rule.fitness]) < 0.0:
            raise ValueError(f"{spec.id}: the parameter {rule.fitness} must not be negative")
        if rule.observe_at:
            for name in (rule.observe_at, rule.prior_shape, rule.prior_rate):
                if float(params[name]) <= 0.0:
                    raise ValueError(f"{spec.id}: the parameter {name} must be greater than 0")
            if float(params[rule.predict_at]) <= float(params[rule.observe_at]):
                raise ValueError(f"{spec.id}: {rule.predict_at} must be later than {rule.observe_at}")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, AgeingAttachmentRule)
        data = {"fitness": float(params[rule.fitness]), "mu": float(params[rule.immediacy]),
                "sigma": float(params[rule.longevity]), "m": float(params[rule.attractiveness]),
                "forecast": bool(rule.observe_at)}
        if rule.observe_at:
            data.update(observe_at=float(params[rule.observe_at]), predict_at=float(params[rule.predict_at]),
                        alpha=float(params[rule.prior_shape]), beta=float(params[rule.prior_rate]))
        return data

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("citations", "expected citations")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        state.data.update(rng=generator(state.seed), u=0.0, n=0, times=[])

    def _expected(self, state: SteppedState) -> float:
        c = state.compiled.data
        return float(c["m"] * math.expm1(c["fitness"] * state.data["u"]))

    def _row(self, state: SteppedState) -> list[float]:
        return [float(state.data["n"]), self._expected(state)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        rate = c["fitness"] * (d["n"] + c["m"])
        u = d["u"] + (d["rng"].exponential() / rate if rate > 0.0 else math.inf)
        if u >= 1.0:
            return "absorbed"
        t = math.exp(c["mu"] + c["sigma"] * float(ndtri(u)))
        if stop.max_time is not None and t >= stop.max_time:
            # the wait is exponential on the clock u, so it can be drawn again from the limit
            d["u"] = float(ndtr((math.log(stop.max_time) - c["mu"]) / c["sigma"]))
            state.time = float(stop.max_time)
            return "time-limit"
        d["u"] = u
        d["n"] += 1
        d["times"].append(t)
        state.time = t
        return None

    def advance(self, state: SteppedState, stop: StopSpec) -> str:
        why = super().advance(state, stop)
        if why == "time-limit":
            state.stop_reason = None  # may be continued with a later limit
        return why

    def _forecast(self, state: SteppedState) -> dict[str, float]:
        """What the events up to the observation time say about the count at
        the prediction time (Shen et al. 2014), and the count the run itself
        has there; not numbers while the run has not reached those times."""
        from .. import analytic_intensity as forecasts

        c, d = state.compiled.data, state.data
        known = math.inf if state.stop_reason == "absorbed" else state.time
        out: dict[str, float] | None = d.get("forecast")
        if out is None:
            out = dict.fromkeys(("events_at_observation", "estimated_fitness", "predicted_events",
                                 "bayes_predicted_events", "bayes_prediction_sd"), math.nan)
            if known >= c["observe_at"]:
                times = np.asarray(d["times"], np.float64)
                out = forecasts.rpp_forecast(times[times <= c["observe_at"]], c["observe_at"],
                                             c["predict_at"], c["mu"], c["sigma"], c["m"],
                                             c["alpha"], c["beta"])
                d["forecast"] = out
        reached = math.nan
        if known >= c["predict_at"]:
            reached = float(np.searchsorted(np.asarray(d["times"], np.float64), c["predict_at"], "right"))
        return {**out, "events_at_prediction": reached}

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        out = {"citations": int(d["n"]), "duration": float(d["times"][-1]) if d["times"] else 0.0,
               "expected_citations": self._expected(state),
               "ultimate_impact": results.citation_ultimate_impact(c["fitness"], c["m"])}
        if c["forecast"]:
            out.update(self._forecast(state))
        return out

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"t": np.asarray(state.data["times"], np.float64)}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        c = state.compiled.data
        expected = min(results.citation_ultimate_impact(min(c["fitness"], 50.0), c["m"]),
                       float(self.default_max_steps))
        return max(1, int(expected) // n_frames)
