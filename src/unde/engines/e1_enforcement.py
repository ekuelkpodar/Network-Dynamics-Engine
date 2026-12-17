"""Engine E1, the Emperor's Dilemma: false enforcement of unpopular norms
(Centola, Willer, Macy 2005).

Executes :class:`~unde.spec.FalseEnforcementRule` on an undirected,
unweighted :class:`~unde.substrates.static.StaticGraph`.  Every agent i has a
private belief B_i (+1 true believer, -1 disbeliever), a conviction S_i, a
public choice C_i (+1 comply, -1 deviate) and an enforcement E_i (+1, -1 or
0).  The initial nodes are the true believers (S = 1); disbelievers draw S
uniformly on (0, S_max].  At the start everyone acts on their belief and no
one enforces.

An agent's update, from its N_i neighbours (Eq. 1 to 3 of the source):

* comply against belief (C_i = -B_i) when (-B_i / N_i) sum_j E_j > S_i,
  otherwise C_i = B_i;
* W_i = (1 - (B_i / N_i) sum_j C_j) / 2, the share of neighbours whose
  behaviour goes against i's belief;
* E_i = -B_i (false enforcement) when B_i != C_i and
  (-B_i / N_i) sum_j E_j > S_i + K; E_i = +B_i (true enforcement) when
  B_i = C_i and S_i W_i > K; otherwise E_i = 0.

``asynchronous`` (the source's default): agents update one at a time in a
fresh random order at every step, each from the current state.
``synchronous``: all agents update at once from the previous step's state.
An agent without neighbours keeps C_i = B_i and E_i = 0.  A run ends
(``absorbed``) when a step changes nothing.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import FalseEnforcementRule, ModelSpec
from .base import Compiled, check_nodes
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState


@njit(cache=True)
def decide(i, belief, conviction, comply, enforce, k, indptr, indices):  # type: ignore[no-untyped-def]
    """Agent i's choices (C_i, E_i) from its neighbours' current state."""
    lo = indptr[i]
    hi = indptr[i + 1]
    n = hi - lo
    b = np.int64(belief[i])
    if n == 0:
        return b, np.int64(0)
    se = 0
    sc = 0
    for j in range(lo, hi):
        se += enforce[indices[j]]
        sc += comply[indices[j]]
    pressure = -b * se / n
    c = -b if pressure > conviction[i] else b
    if c != b:
        e = -b if pressure > conviction[i] + k else np.int64(0)
    else:
        w = (1.0 - b * sc / n) / 2.0
        e = b if conviction[i] * w > k else np.int64(0)
    return c, e


@njit(cache=True)
def sweep(synchronous, belief, conviction, comply, enforce, new_c, new_e, k, indptr, indices, rng):  # type: ignore[no-untyped-def]
    """One step; returns the number of agents whose choices changed."""
    n = belief.shape[0]
    changed = 0
    if synchronous:
        for i in range(n):
            c, e = decide(i, belief, conviction, comply, enforce, k, indptr, indices)
            new_c[i] = c
            new_e[i] = e
            if c != comply[i] or e != enforce[i]:
                changed += 1
        for i in range(n):
            comply[i] = new_c[i]
            enforce[i] = new_e[i]
        return changed
    order = np.arange(n)
    for i in range(n - 1, 0, -1):
        j = randint(rng, i + 1)
        order[i], order[j] = order[j], order[i]
    for i in order:
        c, e = decide(i, belief, conviction, comply, enforce, k, indptr, indices)
        if c != comply[i] or e != enforce[i]:
            changed += 1
        comply[i] = c
        enforce[i] = e
    return changed


@njit(cache=True)
def _start(n, nodes, n_random, s_max, rng):  # type: ignore[no-untyped-def]
    belief = -np.ones(n, np.int8)
    for v in nodes:
        belief[v] = 1
    placed = 0
    while placed < n_random:
        v = randint(rng, n)
        if belief[v] < 0:
            belief[v] = 1
            placed += 1
    conviction = np.ones(n)
    for i in range(n):
        if belief[i] < 0:
            conviction[i] = s_max * (1.0 - uniform(rng))
    return belief, conviction


def _seeds(init: InitSpec, n: int) -> tuple[NDArray[np.int64], int]:
    if init.mode == "nodes":
        return check_nodes(init.nodes, n), 0
    if init.mode == "random":
        if init.count > n:
            raise ValueError("more true believers than agents")
        return np.empty(0, np.int64), int(init.count)
    raise ValueError(f"init mode {init.mode!r} is not available for this model")


class FalseEnforcementEngine(SteppedEngine):
    """Engine E1 for the Emperor's Dilemma (see the module docstring)."""

    code = "E1"
    default_max_steps = 1_000
    time_label = "Step"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, FalseEnforcementRule)
        if not 0.0 < float(params[rule.cost_param]) < 1.0:
            raise ValueError(f"{spec.id}: {rule.cost_param} must be between 0 and 1")
        if not 0.0 < float(params[rule.conviction_param]) <= 1.0:
            raise ValueError(f"{spec.id}: {rule.conviction_param} must be in (0, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, FalseEnforcementRule)
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights")
        return {"indptr": np.asarray(graph.indptr, np.int64), "indices": np.asarray(graph.indices, np.int64),
                "k": float(params[rule.cost_param]), "s_max": float(params[rule.conviction_param]),
                "sync": rule.updating == "synchronous"}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("compliance", "disbelievers complying", "enforcing compliance", "enforcing deviance",
                "false enforcers", "agents that changed")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        nodes, n_random = _seeds(init, n)
        rng = seed_state(np.uint64(state.seed))
        belief, conviction = _start(n, nodes, n_random, c["s_max"], rng)
        state.data.update(rng=rng, belief=belief, conviction=conviction, comply=belief.copy(),
                          enforce=np.zeros(n, np.int8), new_c=np.zeros(n, np.int8),
                          new_e=np.zeros(n, np.int8), changed=0)

    def _shares(self, d: dict[str, Any]) -> tuple[float, float, float, float, float]:
        b, cc, e = d["belief"], d["comply"], d["enforce"]
        dis = b < 0
        n_dis = int(dis.sum())
        return (float(np.mean(cc > 0)),
                float(np.sum((cc > 0) & dis) / n_dis) if n_dis else 0.0,
                float(np.mean(e > 0)), float(np.mean(e < 0)), float(np.mean((e != 0) & (e != b))))

    def _row(self, state: SteppedState) -> list[float]:
        return [*self._shares(state.data), float(state.data["changed"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        d["changed"] = int(sweep(c["sync"], d["belief"], d["conviction"], d["comply"], d["enforce"],
                                 d["new_c"], d["new_e"], c["k"], c["indptr"], c["indices"], d["rng"]))
        state.time = float(state.step + 1)
        return "absorbed" if d["changed"] == 0 else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        comp, dis, pro, anti, false = self._shares(d)
        return {"true_believers": int(np.sum(d["belief"] > 0)), "steps": int(state.step),
                "compliance": comp, "disbeliever_compliance": dis, "enforcing_compliance": pro,
                "enforcing_deviance": anti, "false_enforcers": false}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"belief": d["belief"].astype(np.int64), "conviction": d["conviction"].copy(),
                "comply": d["comply"].astype(np.int64), "enforce": d["enforce"].astype(np.int64)}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return 1
