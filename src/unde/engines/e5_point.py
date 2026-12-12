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

``hawkes`` is the linear Hawkes process with exponentially decaying excitation
(Laub, Taimre, Pollett, arXiv:1507.02822, Eqs. 4 and 13).  With no network it
is one stream with intensity lam + sum_j alpha exp(-beta (t - t_j)).  On a
graph every node is a stream: an event at node j raises the intensity of j by
``alpha`` and of every neighbour i of j by ``alpha_cross`` times the weight of
the edge, and all excitation decays at the one rate ``beta``.  Because the
decay rate is common, the excitation A_i of every stream shrinks by the same
factor between events, so the total intensity is again a constant plus one
decaying exponential and the next event time is sampled exactly as above; the
event is then given to a stream in proportion to the streams' shares of the
part (constant or decaying) that fired.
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
    substrate_kinds = ("none", "static")

    def requires_max_time(self, rule: Any) -> bool:
        # a Hawkes process has a positive background rate and never stops by itself
        return isinstance(rule, PointProcessRule) and rule.process == "hawkes"

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, PointProcessRule)
        if rule.process == "hawkes":
            if np.any(np.asarray(params["lam"], np.float64) <= 0.0):
                raise ValueError(f"{spec.id}: the background rate must be positive")
            return
        n, seeds = float(params["population"]), float(params["seed_events"])
        if n != int(n) or seeds != int(seeds):
            raise ValueError(f"{spec.id}: population and seed_events must be whole numbers")
        if seeds > n:
            raise ValueError(f"{spec.id}: more seed events than the population")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        if rule.process == "hawkes":
            return self._check_hawkes(spec, graph, params)
        n, seeds = float(params["population"]), float(params["seed_events"])
        return {"process": "hawkesn", "N": int(n), "seeds": int(seeds), "mu": float(params["mu"]),
                "kappa": float(params["kappa"]), "theta": float(params["theta"])}

    def _check_hawkes(self, spec: ModelSpec, graph: Any, params: dict[str, Any]) -> dict[str, Any]:
        lam = np.asarray(params["lam"], np.float64)
        networked = graph.kind == "static"
        m = graph.n_nodes if networked else 1
        if lam.ndim == 1 and (not networked or lam.size != m):
            raise ValueError(f"{spec.id}: a list of background rates needs a network and one "
                             f"value per node (got {lam.size} values for {m} stream(s))")
        data: dict[str, Any] = {
            "process": "hawkes", "m": m, "lam": np.ascontiguousarray(np.broadcast_to(lam, (m,))),
            "alpha": float(params["alpha"]), "cross": float(params["alpha_cross"]),
            "beta": float(params["beta"]), "networked": networked,
        }
        data["lam_total"] = float(data["lam"].sum())
        data["lam_cum"] = None if lam.ndim == 0 else np.cumsum(data["lam"])
        if networked:
            w = graph.weights
            data.update(indptr=graph.indptr, indices=graph.indices,
                        jump=None if w is None else data["cross"] * np.asarray(w, np.float64))
        return data

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("events", "intensity")

    def _intensity(self, state: SteppedState) -> float:
        c, d = state.compiled.data, state.data
        if c["process"] == "hawkes":
            return float(c["lam_total"] + d["A"].sum())
        return float((1.0 - d["n"] / c["N"]) * (c["mu"] + d["A"]))

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        if c["process"] == "hawkes":
            state.data.update(rng=generator(state.seed), n=0, A=np.zeros(c["m"]), times=[],
                              nodes=[], background=[], counts=np.zeros(c["m"], np.int64))
            return
        state.data.update(rng=generator(state.seed), n=c["seeds"],
                          A=c["seeds"] * c["kappa"] * c["theta"], times=[0.0] * c["seeds"])

    def _row(self, state: SteppedState) -> list[float]:
        return [float(state.data["n"]), self._intensity(state)]

    def _step_hawkes(self, state: SteppedState, stop: StopSpec) -> str | None:
        if stop.max_time is None:
            raise ValueError("a Hawkes process never stops by itself: give a max_time")
        c, d = state.compiled.data, state.data
        rng, a, beta, m = d["rng"], d["A"], c["beta"], c["m"]
        total = float(a.sum())
        # the decaying part fires within its total mass total/beta, or never
        wait = math.inf
        mass = total / beta
        e = rng.exponential()
        if e < mass:
            wait = -math.log1p(-e / mass) / beta
        wait_background = rng.exponential() / c["lam_total"]
        background = wait_background < wait
        wait = min(wait, wait_background)
        if state.time + wait >= stop.max_time:
            a *= math.exp(-beta * (stop.max_time - state.time))
            state.time = float(stop.max_time)
            return "time-limit"
        state.time += wait
        a *= math.exp(-beta * wait)
        if m == 1:
            i = 0
        else:
            u = rng.random()
            if not background:
                cum = np.cumsum(a)
                i = min(int(np.searchsorted(cum, u * cum[-1], side="right")), m - 1)
            elif c["lam_cum"] is None:
                i = min(int(u * m), m - 1)
            else:
                cum = c["lam_cum"]
                i = min(int(np.searchsorted(cum, u * cum[-1], side="right")), m - 1)
        a[i] += c["alpha"]
        if c["networked"]:
            lo, hi = c["indptr"][i], c["indptr"][i + 1]
            a[c["indices"][lo:hi]] += c["cross"] if c["jump"] is None else c["jump"][lo:hi]
        d["n"] += 1
        d["counts"][i] += 1
        d["times"].append(state.time)
        d["nodes"].append(i)
        d["background"].append(background)
        return None

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if c["process"] == "hawkes":
            return self._step_hawkes(state, stop)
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
        out: dict[str, Any] = {"n_events": int(d["n"]),
                               "duration": float(d["times"][-1]) if d["times"] else 0.0}
        if state.compiled.data["process"] == "hawkes":
            n_background = int(np.count_nonzero(d["background"]))
            out.update(n_background=n_background, n_triggered=int(d["n"]) - n_background,
                       mean_rate=d["n"] / state.time if state.time > 0 else 0.0)
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c = state.compiled.data
        if c["process"] == "hawkes" and c["networked"]:
            return {"events": state.data["counts"].copy(), "excitation": state.data["A"].copy()}
        return {}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        out: dict[str, NDArray[Any]] = {"t": np.asarray(d["times"], np.float64)}
        if state.compiled.data["process"] == "hawkes":
            out["background"] = np.asarray(d["background"], np.bool_)
            if state.compiled.data["networked"]:
                out["node"] = np.asarray(d["nodes"], np.int64)
        return out

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        c = state.compiled.data
        if c["process"] == "hawkes":
            # about one frame per unit of time at the background rate
            return max(1, round(float(c["lam_total"])))
        return max(1, int(c["N"]) // n_frames)
