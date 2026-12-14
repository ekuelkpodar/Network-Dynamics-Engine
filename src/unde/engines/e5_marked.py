"""Engine E5, the ``marked-hawkes`` rule kind
(:class:`~unde.spec.MarkedHawkesRule`): a self-exciting point process in
time whose events carry a magnitude.

The conditional intensity is that of Ogata 1988, Eq. (17) with the response
function of Eq. (14):

    lambda(t) = mu + sum over t_i < t of K exp(beta (m_i - M_r)) / (t - t_i + c)^p.

The engine simulates it by thinning with the conditional intensity (the
method the source refers to, Ogata 1981).  Between events every term of the
sum decreases, so the intensity just after the present moment bounds the
intensity until the next event.  One step of the engine is one candidate:

* wait an exponential time with that bound as its rate;
* accept the candidate as an event with probability (intensity at the
  candidate's time) / (bound); otherwise nothing happens and the next
  candidate is drawn from the lower intensity reached.

An accepted event gets a magnitude M_r + an exponential amount with rate
b ln 10 (the source's Eqs. 2 and 3: magnitudes are independent of the
past), and a cause: the background with probability mu / lambda, an
earlier event with probability proportional to its term of the sum.  The
causes do not influence the process; they split the events into background
events and aftershocks.

The process starts with no events at time 0.  A candidate costs one pass
over the events so far, so a run ends with "size-limit" rather than hold
more than ``event_limit`` events.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import MarkedHawkesRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator


class MarkedHawkesEngine(SteppedEngine):
    """Engine E5 for the self-exciting process with magnitudes (see the
    module docstring)."""

    code = "E5"
    default_max_steps = 200_000
    time_label = "Time"
    substrate_kinds = ("none",)
    needs_max_time = True
    #: a run ends with "size-limit" rather than hold more events than this
    event_limit = 50_000

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, MarkedHawkesRule)
        for name in (rule.background, rule.offset, rule.exponent, rule.magnitude_slope):
            if not float(params[name]) > 0.0:
                raise ValueError(f"{spec.id}: {name} must be greater than 0")
        for name in (rule.productivity, rule.magnitude_effect):
            if float(params[name]) < 0.0:
                raise ValueError(f"{spec.id}: {name} must not be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, MarkedHawkesRule)
        return {"mu": float(params[rule.background]), "k": float(params[rule.productivity]),
                "c": float(params[rule.offset]), "p": float(params[rule.exponent]),
                "beta": float(params[rule.magnitude_effect]),
                "rate": float(params[rule.magnitude_slope]) * math.log(10.0),
                "reference": float(params[rule.reference])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("events", "background", "aftershocks", "intensity", "largest magnitude")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        size = 1024
        # "largest" is the reference magnitude until there is an event: no magnitude is below it
        state.data.update(rng=generator(state.seed), n=0, n_background=0,
                          largest=state.compiled.data["reference"],
                          t=np.empty(size), weight=np.empty(size), magnitude=np.empty(size),
                          parent=np.empty(size, np.int64), intensity=state.compiled.data["mu"])

    def _terms(self, state: SteppedState, when: float) -> NDArray[np.float64]:
        """The terms of the sum in the intensity at time ``when`` (after the last event)."""
        c, d = state.compiled.data, state.data
        n = d["n"]
        return np.asarray(d["weight"][:n] * np.power(when - d["t"][:n] + c["c"], -c["p"]), np.float64)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(d["n"]), float(d["n_background"]), float(d["n"] - d["n_background"]),
                float(d["intensity"]), float(d["largest"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        if stop.max_time is None:
            raise ValueError("a self-exciting process never stops by itself: give a max_time")
        c, d = state.compiled.data, state.data
        rng: np.random.Generator = d["rng"]
        bound = float(d["intensity"])  # the intensity now; it only decreases until the next event
        when = state.time + float(rng.exponential(1.0 / bound))
        if when >= stop.max_time:
            state.time = float(stop.max_time)
            d["intensity"] = c["mu"] + float(self._terms(state, state.time).sum())
            return "time-limit"
        terms = self._terms(state, when)
        total = c["mu"] + float(terms.sum())
        state.time = when
        u = float(rng.random()) * bound
        if u >= total:  # the candidate is not an event
            d["intensity"] = total
            return None
        n = d["n"]
        if n == d["t"].size:
            for key in ("t", "weight", "magnitude", "parent"):
                d[key] = np.concatenate([d[key], np.empty_like(d[key])])
        if u < c["mu"]:
            parent = -1
            d["n_background"] += 1
        else:
            parent = min(int(np.searchsorted(np.cumsum(terms), u - c["mu"], side="right")), n - 1)
        excess = float(rng.exponential(1.0 / c["rate"]))
        weight = c["k"] * math.exp(min(c["beta"] * excess, 700.0))
        d["t"][n], d["weight"][n], d["magnitude"][n], d["parent"][n] = when, weight, c["reference"] + excess, parent
        d["n"] = n + 1
        d["largest"] = max(d["largest"], c["reference"] + excess)
        d["intensity"] = total + weight * c["c"] ** -c["p"]
        if not math.isfinite(d["intensity"]) or d["n"] >= self.event_limit:
            return "size-limit"
        return None

    def advance(self, state: SteppedState, stop: StopSpec) -> str:
        why = super().advance(state, stop)
        if why == "time-limit":
            state.stop_reason = None  # may be continued with a later limit
        return why

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        n, background = int(d["n"]), int(d["n_background"])
        return {"n_events": n, "n_background": background, "n_aftershocks": n - background,
                "mean_rate": n / state.time if state.time > 0 else 0.0,
                "aftershock_fraction": (n - background) / n if n else math.nan,
                "largest_magnitude": float(d["largest"]) if n else math.nan,
                "mean_magnitude": float(d["magnitude"][:n].mean()) if n else math.nan,
                "duration": float(d["t"][n - 1]) if n else 0.0}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        n = d["n"]
        return {"t": d["t"][:n].copy(), "magnitude": d["magnitude"][:n].copy(),
                "parent": d["parent"][:n].copy()}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        # some candidates per frame; a run of the default length has a few thousand of them
        return 16
