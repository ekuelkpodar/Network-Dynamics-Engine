"""Engine E5: point processes, simulated event by event.

``hawkesn`` has intensity (1 - N_t / N) [mu + A(t)] with A(t) the sum over
earlier events of kappa * theta * exp(-theta (t - t_j)).  Between events A decays
exponentially and N_t is constant, so the waiting time to the next event can
be sampled exactly: the event stream is the superposition of a constant-rate
part, c * mu, and a decaying part, c * A * exp(-theta s), with c = 1 - N_t / N.
The decaying part has total mass c * A / theta; with E ~ Exp(1), it fires at
s = -ln(1 - E theta / (c A)) / theta if E < c A / theta, and never otherwise.
The pair (N_t, A) is a Markov state, so a run can stop at a time limit and
continue later without bias.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, PointProcessRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator


class PointProcessEngine(SteppedEngine):
    """Engine E5."""

    code = "E5"
    default_max_steps = 10_000_000
    time_label = "Time"
    substrate_kinds = ("none",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, PointProcessRule)
        n, seeds = float(params["population"]), float(params["seed_events"])
        if n != int(n) or seeds != int(seeds):
            raise ValueError(f"{spec.id}: population and seed_events must be whole numbers")
        if seeds > n:
            raise ValueError(f"{spec.id}: more seed events than the population")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        n, seeds = float(params["population"]), float(params["seed_events"])
        return {"N": int(n), "seeds": int(seeds), "mu": float(params["mu"]),
                "kappa": float(params["kappa"]), "theta": float(params["theta"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("events", "intensity")

    def _intensity(self, state: SteppedState) -> float:
        c, d = state.compiled.data, state.data
        return float((1.0 - d["n"] / c["N"]) * (c["mu"] + d["A"]))

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        state.data.update(rng=generator(state.seed), n=c["seeds"],
                          A=c["seeds"] * c["kappa"] * c["theta"], times=[0.0] * c["seeds"])

    def _row(self, state: SteppedState) -> list[float]:
        return [float(state.data["n"]), self._intensity(state)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        rng = d["rng"]
        share = 1.0 - d["n"] / c["N"]
        if share <= 0.0:
            return "absorbed"
        wait = math.inf
        mass = share * d["A"] / c["theta"]
        e = rng.exponential()
        if e < mass:
            wait = -math.log1p(-e / mass) / c["theta"]
        if c["mu"] > 0.0:
            wait = min(wait, rng.exponential() / (share * c["mu"]))
        if stop.max_time is not None and state.time + wait >= stop.max_time:
            d["A"] *= math.exp(-c["theta"] * (stop.max_time - state.time))
            state.time = float(stop.max_time)
            return "time-limit"
        if math.isinf(wait):
            return "absorbed"
        state.time += wait
        d["A"] = d["A"] * math.exp(-c["theta"] * wait) + c["kappa"] * c["theta"]
        d["n"] += 1
        d["times"].append(state.time)
        return "absorbed" if d["n"] >= c["N"] else None

    def advance(self, state: SteppedState, stop: StopSpec) -> str:
        why = super().advance(state, stop)
        if why == "time-limit":
            state.stop_reason = None  # may be continued with a later limit
        return why

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        return {"n_events": int(d["n"]),
                "duration": float(d["times"][-1]) if d["times"] else 0.0}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"t": np.asarray(state.data["times"], np.float64)}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return max(1, int(state.compiled.data["N"]) // n_frames)
