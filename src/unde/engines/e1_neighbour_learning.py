"""Engine E1, learning from neighbours: agents choose between a known action
and a new one of unknown quality and learn from the outcomes they observe.

Executes :class:`~unde.spec.NeighbourLearningRule` specs on a
:class:`~unde.substrates.static.StaticGraph` without link weights.  It shares
the engine code E1 with the other discrete-state engines;
:func:`unde.engines.engine_for` picks the implementation from the kind of rule.

What is simulated.  The new action pays 1 with probability ``q`` and 0
otherwise; ``q`` is ``theta`` if the new action is good and ``1 - theta`` if
it is bad, and the agents do not know which.  In every period each agent whose
belief (its probability that the new action is good) is at least 1/2 tries the
new action; every agent then sees the outcome of its own trial and of the
trials of the agents it observes, and applies Bayes' rule.

How.  A success multiplies the odds that the new action is good by
``theta / (1 - theta)`` and a failure divides them by the same factor, so an
agent's belief depends only on its starting belief and on the number of
successes minus the number of failures it has seen.  The kernel keeps that
whole number for every agent and compares it with the smallest value at which
the agent's belief reaches 1/2 (computed once from the starting belief), so no
rounding error builds up over a run.  One step of the engine is one period:
outcomes are drawn for the agents on the new action, every agent adds up what
it sees, and all agents choose their next action.  The run is *absorbed* when
nobody takes the new action: the known action teaches nothing, so no belief
can change again.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, NeighbourLearningRule
from .base import Compiled
from .rng import seed_state, uniform
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

#: a belief this close to 1/2 (in units of one observation) counts as exactly 1/2
TIE = 1e-9


@njit(cache=True, nogil=True)
def _period(indptr, indices, act, net, need, outcome, q, rng, totals):  # type: ignore[no-untyped-def]
    """One period.  ``outcome`` receives +1 (success), -1 (failure) or 0 (no
    trial of the new action) for every agent.  Returns the number of agents
    that take the new action next."""
    n = act.shape[0]
    for i in range(n):
        if act[i] == 1:
            totals[0] += 1
            if uniform(rng) < q:
                outcome[i] = 1
                totals[1] += 1
            else:
                outcome[i] = -1
        else:
            outcome[i] = 0
    takers = 0
    for i in range(n):
        seen = outcome[i]
        for j in range(indptr[i], indptr[i + 1]):
            seen += outcome[indices[j]]
        net[i] += seen
        act[i] = 1 if net[i] >= need[i] else 0
        takers += act[i]
    return takers


def log_odds(belief: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.log(belief) - np.log1p(-belief)


def observations_needed(prior: NDArray[np.float64], theta: float) -> NDArray[np.int64]:
    """The smallest (successes - failures) at which an agent with the given
    starting belief holds a belief of at least 1/2."""
    step = math.log(theta / (1.0 - theta))
    return np.ceil(-log_odds(prior) / step - TIE).astype(np.int64)


class NeighbourLearningEngine(SteppedEngine):
    """Engine E1 for learning from neighbours (see the module docstring)."""

    code = "E1"
    default_max_steps = 100_000
    time_label = "Period"
    threaded = True
    substrate_kinds = ("static",)
    allow_directed = True
    init_modes = ("random", "nodes", "values")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, NeighbourLearningRule)
        if not 0.5 < float(params[rule.success]) < 1.0:
            raise ValueError(f"{spec.id}: {rule.success} must lie strictly between 1/2 and 1")
        for name in (rule.prior_seeded, rule.prior_others):
            if not 0.0 < float(params[name]) < 1.0:
                raise ValueError(f"{spec.id}: {name} must lie strictly between 0 and 1 "
                                 "(a belief of exactly 0 or 1 can never change)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, NeighbourLearningRule)
        if graph.n_nodes < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights "
                             "(an agent either observes another or does not)")
        theta = float(params[rule.success])
        return {
            "indptr": np.ascontiguousarray(graph.indptr, np.int64),
            "indices": np.ascontiguousarray(graph.indices, np.int64),
            "theta": theta, "q": theta if params[rule.truth] == "better" else 1.0 - theta,
            "step": math.log(theta / (1.0 - theta)),
            "seeded": float(params[rule.prior_seeded]), "others": float(params[rule.prior_others]),
        }

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, NeighbourLearningRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*self.states(compiled), "mean belief")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        rng = generator(state.seed)
        if init.mode == "values":
            prior = np.asarray(init.values, np.float64)
            if prior.ndim != 1 or prior.size != n:
                raise ValueError(f"there must be one starting belief per node ({n})")
            if not np.all((prior > 0.0) & (prior < 1.0)):
                raise ValueError("starting beliefs must lie strictly between 0 and 1")
        else:
            prior = np.full(n, c["others"], np.float64)
            prior[choose_nodes(init, n, rng)] = c["seeded"]
        need = observations_needed(prior, c["theta"])
        net = np.zeros(n, np.int64)
        act = (net >= need).astype(np.int8)
        state.codes = act
        state.data.update(
            prior=prior, need=need, net=net, outcome=np.zeros(n, np.int64), totals=np.zeros(2, np.int64),
            rng=seed_state(np.uint64(rng.integers(0, 2**63))), initial=act.copy(),
            takers=int(act.sum()), periods=0, abandoned_at=None, all_new_at=None)
        if state.data["takers"] == n:
            state.data["all_new_at"] = 1

    def _belief(self, state: SteppedState) -> NDArray[np.float64]:
        c, d = state.compiled.data, state.data
        x = log_odds(d["prior"]) + c["step"] * d["net"]
        out: NDArray[np.float64] = 1.0 / (1.0 + np.exp(-x))
        return out

    def _row(self, state: SteppedState) -> list[float]:
        n = state.compiled.graph.n_nodes
        takers = state.data["takers"]
        return [float(n - takers), float(takers), float(self._belief(state).mean())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if d["takers"] == 0:
            if d["abandoned_at"] is None:
                d["abandoned_at"] = d["periods"] + 1
            return "absorbed"
        d["takers"] = int(_period(c["indptr"], c["indices"], state.codes, d["net"], d["need"],
                                  d["outcome"], c["q"], d["rng"], d["totals"]))
        d["periods"] += 1
        state.time = float(d["periods"])
        if d["takers"] == 0:
            d["abandoned_at"] = d["periods"] + 1
            return "absorbed"
        if d["all_new_at"] is None and d["takers"] == state.compiled.graph.n_nodes:
            d["all_new_at"] = d["periods"] + 1
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        rule = state.compiled.rule
        n = state.compiled.graph.n_nodes
        takers = int(d["takers"])
        known, new = (s.replace(" ", "_") for s in rule.states)
        return {
            "n_nodes": n, "periods": int(d["periods"]),
            f"final_{new}": takers, f"final_{known}": n - takers,
            f"all_{new}": int(takers == n), f"all_{known}": int(takers == 0),
            "same_action": int(takers in (0, n)),
            "abandoned_period": float("nan") if d["abandoned_at"] is None else float(d["abandoned_at"]),
            f"first_period_all_{new}": float("nan") if d["all_new_at"] is None else float(d["all_new_at"]),
            "mean_belief": float(self._belief(state).mean()),
            "trials": int(d["totals"][0]), "successes": int(d["totals"][1]),
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        d = state.data
        return {"final_state": state.codes.copy(), "initial_state": d["initial"],
                "belief": self._belief(state), "initial_belief": d["prior"].copy(),
                "successes_minus_failures_seen": d["net"].copy(), "last_outcome": d["outcome"].copy()}
