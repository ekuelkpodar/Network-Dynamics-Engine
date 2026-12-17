"""Engine E5, three models of activity over time, each with its own rule kind.

``discounted-growth`` (:class:`~unde.spec.DiscountedGrowthRule`): one count
grows by a random factor at every step, N_t = (1 + r_t X_t) N_(t-1), with
independent positive X_t and a discount r_t that decays from r_1 = 1 towards
0 (:func:`novelty`).  The engine keeps log(N_t / N_0) as a running sum of
log(1 + r_t X_t), so the count never loses precision.

``cascading-poisson`` (:class:`~unde.spec.CascadingPoissonRule`): primary
events come from a Poisson process whose rate is constant within each division
of the day and repeats every week.  Because the rate is piecewise constant its
integral is piecewise linear, and the next primary event is found exactly by
inverting that integral at the current value plus a unit exponential
(:func:`next_periodic_event`).  A primary event starts an active interval of k
further events with exponential gaps; the primary process is switched off
until the last of them.  Both parts are memoryless, so a run that stops at a
time limit can be continued without bias.  One step of the engine is one event.

``spike-chain`` (:class:`~unde.spec.SpikeChainRule`): every unit of a network
spikes or not at each step, all at once, with a probability set by the input
it has received since its own last spike.  With the kernel g(s) = leak^(s-1)
that input obeys U <- leak U + (weighted spikes of the step), and U <- (weighted
spikes of the step) for a unit that spiked at the step, so one step costs one
sparse matrix-vector product.  The two halves of a step are the functions
:func:`spike_probability` and :func:`update_potential`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import CascadingPoissonRule, DiscountedGrowthRule, ModelSpec, SpikeChainRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

Floats = NDArray[np.float64]

HOURS_PER_DAY = 24.0
HOURS_PER_WEEK = 168.0


# ------------------------------------------------------- discounted growth
def novelty(t: Any, rate: float, exponent: float) -> Any:
    """The discount r_t = exp(-rate (t^exponent - 1)) at step(s) t >= 1; r_1 = 1."""
    return np.exp(-rate * (np.asarray(t, np.float64) ** exponent - 1.0))


class DiscountedGrowthEngine(SteppedEngine):
    """Engine E5 for discounted multiplicative growth (see the module docstring)."""

    code = "E5"
    #: one day in minutes, the span of the source's measurements; a run has no end of its own
    default_max_steps = 1_440
    time_label = "Step"
    substrate_kinds = ("none",)
    #: log growth above which the count no longer fits a floating-point number
    _LOG_LIMIT = 700.0

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, DiscountedGrowthRule)
        for name in (rule.initial, rule.mean, rule.mean_to_variance, rule.decay_exponent):
            if float(params[name]) <= 0.0:
                raise ValueError(f"{spec.id}: the parameter {name} must be greater than 0")
        if float(params[rule.decay_rate]) < 0.0:
            raise ValueError(f"{spec.id}: the parameter {rule.decay_rate} must not be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, DiscountedGrowthRule)
        mean = float(params[rule.mean])
        variance = mean / float(params[rule.mean_to_variance])
        return {"n0": float(params[rule.initial]), "mean": mean, "variance": variance,
                "noise": str(params[rule.noise]), "rate": float(params[rule.decay_rate]),
                "exponent": float(params[rule.decay_exponent])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("count", "log growth", "novelty of the next step")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        state.data.update(rng=generator(state.seed), log_growth=0.0)

    def _row(self, state: SteppedState) -> list[float]:
        c = state.compiled.data
        growth = float(state.data["log_growth"])
        return [c["n0"] * math.exp(growth), growth, self._discount(state, state.step + 1)]

    @staticmethod
    def _discount(state: SteppedState, t: int) -> float:
        """:func:`novelty` at one step, without array overhead."""
        c = state.compiled.data
        return math.exp(-c["rate"] * (float(t) ** c["exponent"] - 1.0))

    def _draw(self, state: SteppedState) -> float:
        """One positive X with the model's mean and variance."""
        c, rng = state.compiled.data, state.data["rng"]
        mean, variance = c["mean"], c["variance"]
        if c["noise"] == "gamma":
            return float(rng.gamma(mean * mean / variance, variance / mean))
        spread = math.log1p(variance / (mean * mean))
        return float(rng.lognormal(math.log(mean) - 0.5 * spread, math.sqrt(spread)))

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        t = state.step + 1
        gain = math.log1p(self._discount(state, t) * self._draw(state))
        if d["log_growth"] + gain > self._LOG_LIMIT:
            return "size-limit"
        d["log_growth"] += gain
        state.time = float(t)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        growth = float(state.data["log_growth"])
        return {"final_count": state.compiled.data["n0"] * math.exp(growth), "log_growth": growth,
                "steps": int(state.time)}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return max(1, self.default_max_steps // n_frames)


# ------------------------------------------------------- cascading Poisson
def weekly_rate(per_week: float, weekly: Floats, daily: Floats) -> tuple[Floats, float]:
    """The primary rate (events per hour) in each division of the week, and the
    width of a division in hours.  ``weekly`` holds the seven day weights and
    ``daily`` the weights of the equal divisions of a day; each is normalised
    to sum to 1, so the rate integrates to ``per_week`` over the week."""
    week = np.asarray(weekly, np.float64)
    day = np.asarray(daily, np.float64)
    width = HOURS_PER_DAY / day.size
    share = np.outer(week / week.sum(), day / day.sum()).ravel()
    return per_week * share / width, width


def next_periodic_event(t: float, cum: Floats, rate: Floats, width: float, e: float) -> float:
    """The time of the first event after ``t`` of a Poisson process whose rate
    is ``rate[b]`` in division b of the week (each ``width`` hours long) and
    repeats weekly; ``cum`` holds the integral of the rate from the start of
    the week to the start of each division (and, last, the whole week) and
    ``e`` is a unit-exponential draw.  Exact: the integrated rate from ``t`` to
    the returned time equals ``e``."""
    total = float(cum[-1])
    pos = math.fmod(t, HOURS_PER_WEEK)
    start = t - pos
    b = min(int(pos / width), rate.size - 1)
    target = float(cum[b]) + float(rate[b]) * (pos - b * width) + e
    weeks = math.floor(target / total)
    rem = target - weeks * total
    if rem <= 0.0:  # exactly at the end of a week
        weeks -= 1
        rem = total
    # the last division whose start lies strictly below rem; its rate is positive
    b = int(np.searchsorted(cum, rem, side="left")) - 1
    return start + weeks * HOURS_PER_WEEK + b * width + (rem - float(cum[b])) / float(rate[b])


class CascadingPoissonEngine(SteppedEngine):
    """Engine E5 for the cascading periodic Poisson process (see the module docstring)."""

    code = "E5"
    default_max_steps = 10_000_000
    time_label = "Time"
    substrate_kinds = ("none",)
    needs_max_time = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, CascadingPoissonRule)
        if float(params[rule.per_week]) <= 0.0 or float(params[rule.burst_rate]) <= 0.0:
            raise ValueError(f"{spec.id}: the parameters {rule.per_week} and {rule.burst_rate} must be greater than 0")
        if np.asarray(params[rule.weekly]).size != 7:
            raise ValueError(f"{spec.id}: the parameter {rule.weekly} needs seven numbers, one per day of the week")
        for name in (rule.weekly, rule.daily, rule.burst_sizes):
            values = np.asarray(params[name], np.float64)
            if np.any(values < 0.0) or values.sum() <= 0.0:
                raise ValueError(f"{spec.id}: the parameter {name} must hold numbers that are not negative "
                                 "and not all zero")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, CascadingPoissonRule)
        rate, width = weekly_rate(float(params[rule.per_week]), np.asarray(params[rule.weekly], np.float64),
                                  np.asarray(params[rule.daily], np.float64))
        sizes = np.asarray(params[rule.burst_sizes], np.float64)
        sizes = sizes / sizes.sum()
        return {"rate": rate, "width": width, "cum": np.concatenate([[0.0], np.cumsum(rate * width)]),
                "burst_rate": float(params[rule.burst_rate]), "sizes_cum": np.cumsum(sizes),
                "mean_size": float(np.dot(np.arange(sizes.size), sizes))}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("events", "active intervals")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        state.data.update(rng=generator(state.seed), left=0, times=[], primary=[], n_primary=0)

    def _row(self, state: SteppedState) -> list[float]:
        return [float(len(state.data["times"])), float(state.data["n_primary"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        if stop.max_time is None:
            raise ValueError("this process never stops by itself: give a max_time")
        c, d = state.compiled.data, state.data
        rng = d["rng"]
        in_burst = d["left"] > 0
        if in_burst:
            when = state.time + rng.exponential() / c["burst_rate"]
        else:
            when = next_periodic_event(state.time, c["cum"], c["rate"], c["width"],
                                       max(float(rng.exponential()), 1e-300))
        if when >= stop.max_time:
            state.time = float(stop.max_time)
            return "time-limit"
        state.time = float(when)
        d["times"].append(state.time)
        d["primary"].append(not in_burst)
        if in_burst:
            d["left"] -= 1
        else:
            cum = c["sizes_cum"]
            d["left"] = min(int(np.searchsorted(cum, rng.random() * cum[-1], side="right")), cum.size - 1)
            d["n_primary"] += 1
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        n = len(d["times"])
        return {"n_events": n, "n_active_intervals": int(d["n_primary"]),
                "duration": float(d["times"][-1]) if n else 0.0,
                "events_per_week": n / state.time * HOURS_PER_WEEK if state.time > 0 else 0.0,
                "mean_interval": float((d["times"][-1] - d["times"][0]) / (n - 1)) if n > 1 else float("nan")}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"t": np.asarray(d["times"], np.float64), "primary": np.asarray(d["primary"], np.bool_)}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        # about one frame per active interval
        return max(1, round(1.0 + float(state.compiled.data["mean_size"])))


# ------------------------------------------------------------- spike chains
def spike_probability(potential: Floats, floor: float, gain: float) -> Floats:
    """phi(u) = min(1, max(floor, floor + gain u)) for every unit."""
    return np.clip(floor + gain * potential, floor, 1.0)


def update_potential(potential: Floats, spiked: NDArray[np.bool_], incoming: Any, leak: float) -> Floats:
    """The input each unit has accumulated for the next step: the weighted
    spikes of this step, plus ``leak`` times the old value for a unit that did
    not spike (a unit that spiked forgets what it had).  ``incoming`` is the
    transposed weight matrix: row i holds the weights of the links into i."""
    return np.asarray(np.where(spiked, 0.0, leak * potential) + incoming @ spiked.astype(np.float64),
                      np.float64)


class SpikeChainEngine(SteppedEngine):
    """Engine E5 for interacting spike chains (see the module docstring)."""

    code = "E5"
    #: chosen; a run has no end of its own
    default_max_steps = 1_000
    time_label = "Step"
    substrate_kinds = ("static",)
    allow_directed = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SpikeChainRule)
        for name in (rule.floor, rule.leak):
            if not 0.0 <= float(params[name]) <= 1.0:
                raise ValueError(f"{spec.id}: the parameter {name} must lie between 0 and 1")
        if float(params[rule.gain]) < 0.0:
            raise ValueError(f"{spec.id}: the parameter {rule.gain} must not be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, SpikeChainRule)
        if graph.n_nodes < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        return {"incoming": graph.to_scipy().T.tocsr(), "floor": float(params[rule.floor]),
                "gain": float(params[rule.gain]), "leak": float(params[rule.leak])}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, SpikeChainRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*self.states(compiled), "mean chance of a spike at the next step")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.graph.n_nodes
        state.codes = np.zeros(n, np.int8)
        zeros = np.zeros(n)
        state.data.update(
            rng=generator(state.seed), potential=zeros.copy(), spikes=np.zeros(n, np.int64),
            last=np.full(n, -1, np.int64), previous=np.zeros(n, np.int64),
            # sums over a unit's inter-spike intervals, and over its pairs of successive intervals
            n_isi=np.zeros(n, np.int64), sum_isi=zeros.copy(), n_pairs=np.zeros(n, np.int64),
            sum_a=zeros.copy(), sum_b=zeros.copy(), sum_ab=zeros.copy())

    def _chance(self, state: SteppedState) -> Floats:
        c = state.compiled.data
        return spike_probability(state.data["potential"], c["floor"], c["gain"])

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        spiking = int(state.codes.sum())
        return [float(state.codes.size - spiking), float(spiking), float(self._chance(state).mean())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        t = state.step + 1
        chance = self._chance(state)
        spiked = d["rng"].random(chance.size) < chance
        d["potential"] = update_potential(d["potential"], spiked, c["incoming"], c["leak"])
        state.codes = spiked.astype(np.int8)
        d["spikes"] += spiked
        # inter-spike intervals; the start of the run is not a spike, so the first spike closes none
        closes = spiked & (d["last"] >= 0)
        interval = np.where(closes, t - d["last"], 0)
        pair = closes & (d["previous"] > 0)
        d["n_isi"] += closes
        d["sum_isi"] += interval
        d["n_pairs"] += pair
        d["sum_a"] += np.where(pair, d["previous"], 0)
        d["sum_b"] += np.where(pair, interval, 0)
        d["sum_ab"] += np.where(pair, d["previous"] * interval, 0)
        d["previous"] = np.where(closes, interval, d["previous"])
        d["last"] = np.where(spiked, t, d["last"])
        state.time = float(t)
        return None

    def _interval_statistics(self, state: SteppedState) -> tuple[Floats, Floats]:
        """Per unit: the mean inter-spike interval and the covariance of
        successive intervals (NaN where there are too few to tell)."""
        d = state.data
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(d["n_isi"] > 0, d["sum_isi"] / d["n_isi"], np.nan)
            pairs = d["n_pairs"].astype(np.float64)
            cov = np.where(pairs > 1, d["sum_ab"] / pairs - d["sum_a"] * d["sum_b"] / pairs**2, np.nan)
        return mean, cov

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        assert state.codes is not None
        n, steps = state.codes.size, int(state.step)
        a, b = (s.replace(" ", "_") for s in state.compiled.rule.states)
        cov = self._interval_statistics(state)[1]
        total = int(d["n_isi"].sum())
        return {"n_nodes": n, f"final_{a}": int(n - state.codes.sum()), f"final_{b}": int(state.codes.sum()),
                "n_spikes": int(d["spikes"].sum()),
                "mean_rate": float(d["spikes"].sum() / (n * steps)) if steps else float("nan"),
                "mean_interval": float(d["sum_isi"].sum() / total) if total else float("nan"),
                "mean_interval_covariance": (float(np.nanmean(cov)) if np.any(np.isfinite(cov))
                                             else float("nan")),
                "steps": steps}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        assert state.codes is not None
        mean, cov = self._interval_statistics(state)
        return {"final_state": state.codes.copy(), "spikes": d["spikes"].copy(),
                "rate": d["spikes"] / max(int(state.step), 1), "potential": d["potential"].copy(),
                "chance_of_spike": self._chance(state), "mean_interval": mean,
                "interval_covariance": cov}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return 1
