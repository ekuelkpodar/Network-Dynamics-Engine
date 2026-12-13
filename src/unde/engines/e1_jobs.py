"""Engine E1, job contacts: agents hear of jobs at random and employed agents
pass the news to unemployed acquaintances (Calvo-Armengol and Jackson 2004).

Executes :class:`~unde.spec.JobContactRule` specs on an undirected, unweighted
:class:`~unde.substrates.static.StaticGraph`, in discrete periods.

One period (:func:`period`), decided from who is employed at its start:

1. every agent hears of a job opening with the arrival probability,
   independently of the others;
2. an unemployed agent that hears of one takes it; an employed agent that
   hears of one passes the news to one of its acquaintances that are
   unemployed (at the start of the period), each with the same chance, and
   that acquaintance takes the job; with no unemployed acquaintance the news
   is lost.  An agent that gets several offers takes one job;
3. every employed agent, those hired in this period included, loses the job
   with the breakup probability.

The node states are coded 0 unemployed, 1 employed.  A run has no end of its
own.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import JobContactRule, ModelSpec
from .base import Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

Ints = NDArray[np.int64]


@njit(cache=True, nogil=True)
def period(indptr: Ints, indices: Ints, employed: NDArray[np.int8], hired: NDArray[np.int8],
           arrival: float, breakup: float, rng: NDArray[np.uint64], idle_periods: Ints) -> int:
    """One period, in place; returns the number of agents employed at its end.

    ``employed`` holds 1 for the agents employed at the start and is replaced
    by the state at the end; ``hired`` is scratch space of the same size (all
    zero on entry and on exit); ``idle_periods`` counts, per agent, the periods
    that ended with the agent unemployed.
    """
    n = employed.size
    for i in range(n):
        if uniform(rng) < arrival:
            if employed[i] == 0:
                hired[i] = 1
                continue
            idle = 0
            for q in range(indptr[i], indptr[i + 1]):
                if employed[indices[q]] == 0:
                    idle += 1
            if idle == 0:
                continue  # everybody this agent knows has a job: the news is lost
            pick = randint(rng, idle)
            for q in range(indptr[i], indptr[i + 1]):
                if employed[indices[q]] == 0:
                    if pick == 0:
                        hired[indices[q]] = 1
                        break
                    pick -= 1
    working = 0
    for i in range(n):
        if employed[i] == 1 or hired[i] == 1:
            employed[i] = 0 if uniform(rng) < breakup else 1
        hired[i] = 0
        if employed[i] == 1:
            working += 1
        else:
            idle_periods[i] += 1
    return working


class JobContactEngine(SteppedEngine):
    """Engine E1 for the job-contact network (see the module docstring)."""

    code = "E1"
    #: the number of periods shown in Figs. 7 and 8 of the source; a run has no end of its own
    default_max_steps = 100
    time_label = "Period"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, JobContactRule)
        for name in (rule.arrival, rule.breakup):
            if not 0.0 <= float(params[name]) <= 1.0:
                raise ValueError(f"{spec.id}: {name} is a probability and must lie between 0 and 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, JobContactRule)
        if graph.n_nodes < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights "
                             "(two agents know each other or they do not)")
        return {"indptr": graph.indptr.astype(np.int64), "indices": graph.indices.astype(np.int64),
                "arrival": float(params[rule.arrival]), "breakup": float(params[rule.breakup]),
                "start": str(params[rule.start])}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, JobContactRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return self.states(compiled)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        gen = generator(state.seed)
        if c["start"] == "all-employed":
            codes = np.ones(n, np.int8)
        elif c["start"] == "all-unemployed":
            codes = np.zeros(n, np.int8)
        else:  # chosen-employed
            codes = np.zeros(n, np.int8)
            codes[choose_nodes(init, n, gen)] = 1
        state.codes = codes
        state.data.update(rng=seed_state(np.uint64(gen.integers(0, 2**63))), hired=np.zeros(n, np.int8),
                          idle_periods=np.zeros(n, np.int64), initial=codes.copy())

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        working = int(state.codes.sum())
        return [float(state.codes.size - working), float(working)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        period(c["indptr"], c["indices"], state.codes, d["hired"], c["arrival"], c["breakup"], d["rng"],
               d["idle_periods"])
        state.time = float(state.step + 1)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        assert state.codes is not None
        n = state.codes.size
        idle = np.asarray(state.rows, np.float64).reshape(-1, 2)[:, 0] / n
        after = idle[1:] if idle.size > 1 else idle  # the periods of the run, without the start
        late = idle[idle.size // 2:]
        return {"n_agents": int(n), "periods": int(state.step),
                "initially_employed": int(state.data["initial"].sum()),
                "final_employed": int(state.codes.sum()),
                "final_unemployment_rate": float(idle[-1]),
                "mean_unemployment_rate": float(after.mean()),
                "late_mean_unemployment_rate": float(late.mean()),
                "highest_unemployment_rate": float(after.max()),
                "share_of_periods_with_full_employment": float(np.mean(after == 0.0))}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "initial_state": state.data["initial"].copy(),
                "share_of_periods_unemployed": state.data["idle_periods"] / max(int(state.step), 1)}
