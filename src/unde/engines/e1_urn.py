"""Engine E1, urn contagion: reinforced draws from urns pooled over neighbours.

Executes :class:`~unde.spec.UrnContagionRule` specs on an undirected,
unweighted :class:`~unde.substrates.static.StaticGraph`, in discrete time.

Every node i owns an urn holding ``red[i]`` red balls out of ``total[i]``.
The probability that node i draws red at the next step is the share of red in
its super urn, the urns of i and of its neighbours pooled:

    S_i = (red_i + sum over neighbours j of red_j) / (total_i + sum of total_j).

All nodes draw at once, from the urns as they were before the step.  A node
that drew red gains ``add_red`` red balls, one that drew black gains
``add_black`` black balls, in its own urn.  With a finite memory M the balls
added at a step are removed again after M further steps, so that the urns
always hold the starting balls plus the additions of the last M steps.

The two halves of a step are separate functions, :func:`draw_probabilities`
and :func:`add_draws`, so that the update can be driven with prescribed draws
(the verification tests enumerate every history of a small network that way).
Time 0 is the state before the first draw: no node has a state yet and all are
shown in ``states[0]``.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, UrnContagionRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

Floats = NDArray[np.float64]


def draw_probabilities(adjacency: Any, red: Floats, total: Floats) -> Floats:
    """For every node, the share of red balls in its super urn.  ``adjacency``
    is the 0/1 adjacency matrix (sparse, no self-links)."""
    return np.asarray((red + adjacency @ red) / (total + adjacency @ total), np.float64)


def add_draws(red: Floats, total: Floats, drew_red: NDArray[np.bool_], add_red: float, add_black: float,
              sign: float = 1.0) -> None:
    """Add to every urn the balls its node's draw earns (``sign`` -1 takes them out again)."""
    red += sign * add_red * drew_red
    total += sign * np.where(drew_red, add_red, add_black)


def _whole(spec: ModelSpec, params: dict[str, Any], name: str) -> int:
    value = float(params[name])
    if value != int(value) or value < 0:
        raise ValueError(f"{spec.id}: {name} must be a whole number, 0 or more")
    return int(value)


class UrnContagionEngine(SteppedEngine):
    """Engine E1 for urn contagion (see the module docstring)."""

    code = "E1"
    #: the run length of the source's simulations; there is no state in which a run ends by itself
    default_max_steps = 1_000
    time_label = "Step"
    substrate_kinds = ("static",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, UrnContagionRule)
        _whole(spec, params, rule.memory)
        for name in (rule.red, rule.black):
            if np.any(np.asarray(params[name], np.float64) <= 0):
                raise ValueError(f"{spec.id}: every urn must start with some balls of each colour "
                                 f"({name} must be greater than 0)")
        if float(params[rule.add_red]) < 0 or float(params[rule.add_black]) < 0:
            raise ValueError(f"{spec.id}: the numbers of balls added must not be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, UrnContagionRule)
        n = graph.n_nodes
        if n < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights "
                             "(the urns of all neighbours are pooled whole)")

        def per_node(name: str) -> Floats:
            value = np.asarray(params[name], np.float64)
            if value.ndim == 1 and value.size != n:
                raise ValueError(f"{spec.id}: {name} needs one number, or one per node ({n})")
            return np.broadcast_to(value, (n,)).astype(np.float64)

        adjacency = graph.to_scipy()
        if adjacency.diagonal().any():
            raise ValueError(f"{spec.id}: the network must not have links from a node to itself")
        return {"adjacency": adjacency, "red": per_node(rule.red), "black": per_node(rule.black),
                "add_red": float(params[rule.add_red]), "add_black": float(params[rule.add_black]),
                "memory": _whole(spec, params, rule.memory)}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, UrnContagionRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*self.states(compiled), "mean share of red in own urn", "mean chance of a red draw")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        state.codes = np.zeros(n, np.int8)
        state.data.update(rng=generator(state.seed), red=c["red"].copy(), total=c["red"] + c["black"],
                          history=deque(), red_draws=np.zeros(n, np.int64),
                          first=np.zeros(n, np.int8))

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        infected = int(state.codes.sum())
        chance = draw_probabilities(c["adjacency"], d["red"], d["total"])
        return [float(state.codes.size - infected), float(infected),
                float(np.mean(d["red"] / d["total"])), float(chance.mean())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        red, total = d["red"], d["total"]
        chance = draw_probabilities(c["adjacency"], red, total)
        drew_red = d["rng"].random(chance.size) < chance
        add_draws(red, total, drew_red, c["add_red"], c["add_black"])
        if c["memory"]:
            d["history"].append(drew_red)
            if len(d["history"]) > c["memory"]:
                add_draws(red, total, d["history"].popleft(), c["add_red"], c["add_black"], sign=-1.0)
        state.codes = drew_red.astype(np.int8)
        if state.step == 0:
            d["first"] = state.codes.copy()
        d["red_draws"] += drew_red
        state.time = float(state.step + 1)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        assert state.codes is not None
        n = state.codes.size
        a, b = (s.replace(" ", "_") for s in state.compiled.rule.states)
        steps = int(state.step)
        row = self._row(state)
        return {"n_nodes": n, f"final_{b}": int(state.codes.sum()), f"final_{a}": int(n - state.codes.sum()),
                f"share_{b}_last_step": float(state.codes.mean()),
                f"share_{b}_all_steps": float(d["red_draws"].sum() / (n * steps)) if steps else float("nan"),
                "mean_red_share_own_urn": row[2], "mean_chance_of_red": row[3], "steps": steps}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        assert state.codes is not None
        steps = max(int(state.step), 1)
        return {"final_state": state.codes.copy(), "first_state": d["first"].copy(),
                "share_of_red_draws": d["red_draws"] / steps, "red_share_own_urn": d["red"] / d["total"]}
