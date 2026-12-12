"""Engine E2, an independent cascade with positive and negative activation.

Executes :class:`~unde.spec.SignedCascadeRule`: the IC-N model of Chen et al.
(Sec. 2 and Algorithm 1 of the source).  Every node is neutral, positive or
negative.  The nodes activated in one round try, in the next, to activate
their neutral out-neighbours; a node activated by a negative node is
negative, a node activated by a positive node stays positive with the
quality factor q and turns negative otherwise.

The main E2 kernel is not used because it has one active state and lets the
nodes of the frontier act in a fixed order.  Here the identity of the node
that activates a target matters, and the source fixes it: the nodes that try
to activate a target do so in a uniformly random order, drawn separately for
every target, and the first success counts.  The attempts succeed
independently of that order, so the first success in a random order is a
uniform draw among the attempts that succeed; the engine draws all attempts
of a round at once and then picks one successful attempt per target
uniformly at random, which is the same process.

One step is one round.  The work of a round is proportional to the number of
out-edges of the nodes activated in the round before, and every node is
activated at most once.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SignedCascadeRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

NEUTRAL, POSITIVE, NEGATIVE = 0, 1, 2

SOURCES = ("inverse-in-degree", "uniform", "edge-weights")


class SignedCascadeEngine(SteppedEngine):
    """Engine E2 for :class:`~unde.spec.SignedCascadeRule` (see the module docstring)."""

    code = "E2"
    default_max_steps = 10_000_000  # rounds; a cascade needs at most n_nodes rounds
    time_label = "Round"
    allow_directed = True
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SignedCascadeRule)
        if params[rule.probability_source] not in SOURCES:
            raise ValueError(f"{spec.id}: {rule.probability_source} must be one of {SOURCES}")
        for name in (rule.probability, rule.quality):
            if not 0.0 <= float(params[name]) <= 1.0:
                raise ValueError(f"{spec.id}: {name} is a probability and must lie in [0, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, SignedCascadeRule)
        source = str(params[rule.probability_source])
        targets = np.asarray(graph.indices, np.int64)
        if source == "edge-weights":
            if graph.weights is None:
                raise ValueError(f"{spec.id}: edge weights were asked for as probabilities but the "
                                 "graph has no weights")
            prob = np.asarray(graph.weights, np.float64)
            if np.any((prob < 0.0) | (prob > 1.0)):
                raise ValueError(f"{spec.id}: edge weights used as probabilities must lie in [0, 1]")
        elif source == "uniform":
            prob = np.full(targets.size, float(params[rule.probability]))
        else:
            # every edge counted here ends at its target, so the in-degree is at least 1
            prob = 1.0 / np.asarray(graph.in_degree, np.float64)[targets]
        return {"prob": prob, "targets": targets, "indptr": np.asarray(graph.indptr, np.int64),
                "q": float(params[rule.quality])}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("neutral", "positive", "negative")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("positive", "negative", "neutral")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        rng = generator(state.seed)
        start = choose_nodes(init, n, rng)
        codes = np.zeros(n, np.int8)
        codes[start] = np.where(rng.random(start.size) < c["q"], POSITIVE, NEGATIVE)
        when = np.full(n, np.nan)
        when[start] = 0.0
        state.codes = codes
        state.data.update(rng=rng, frontier=start, when=when, rounds=0)

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        counts = np.bincount(state.codes, minlength=3)
        return [float(counts[POSITIVE]), float(counts[NEGATIVE]), float(counts[NEUTRAL])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        codes = state.codes
        assert codes is not None
        rng: np.random.Generator = d["rng"]
        frontier: NDArray[np.int64] = d["frontier"]
        if frontier.size == 0:
            return "absorbed"
        state.time += 1.0
        lo, hi = c["indptr"][frontier], c["indptr"][frontier + 1]
        length = hi - lo
        total = int(length.sum())
        # the positions, in the edge arrays, of all out-edges of the frontier, and their sources
        edge = np.repeat(lo - np.concatenate(([0], np.cumsum(length)[:-1])), length) + np.arange(total)
        source = np.repeat(frontier, length)
        open_ = codes[c["targets"][edge]] == NEUTRAL
        edge, source = edge[open_], source[open_]
        hit = rng.random(edge.size) < c["prob"][edge]
        edge, source = edge[hit], source[hit]
        if edge.size == 0:
            d["frontier"] = np.empty(0, np.int64)
            return "absorbed"
        target = c["targets"][edge]
        # one successful attempt per target, uniformly at random: the smallest of independent keys
        order = np.lexsort((rng.random(edge.size), target))
        target, source = target[order], source[order]
        first = np.concatenate(([True], target[1:] != target[:-1]))
        new, by = target[first], source[first]
        stays = rng.random(new.size) < c["q"]
        codes[new] = np.where((codes[by] == POSITIVE) & stays, POSITIVE, NEGATIVE)
        d["when"][new] = state.time
        d["frontier"] = new
        d["rounds"] = int(state.time)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        assert state.codes is not None
        counts = np.bincount(state.codes, minlength=3)
        n = state.codes.size
        active = int(counts[POSITIVE] + counts[NEGATIVE])
        return {"n_positive": int(counts[POSITIVE]), "n_negative": int(counts[NEGATIVE]),
                "cascade_size": active, "positive_share": float(counts[POSITIVE] / n),
                "positive_share_of_active": float(counts[POSITIVE] / active) if active else 0.0,
                "duration": int(state.data["rounds"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "activation_round": state.data["when"].copy()}
