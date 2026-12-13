"""Engine E2, activation that depends on the set of active in-neighbours.

Executes :class:`~unde.spec.SetActivationRule`: the general threshold model
and the triggering model of Kempe, Kleinberg and Tardos (Sec. 4 of the
source).  Nodes switch on once and never off; the run proceeds in
synchronous rounds, and the nodes activated in one round act on their
out-neighbours in the next.

``threshold-function``.  Every node v draws a threshold uniformly at random
when the run is set up and becomes active in the round after f_v(S) has
reached it, S being the set of its active in-neighbours.  The functions the
engine offers depend on S through three running totals only (the number of
active in-neighbours, the sum of their link values, the product of one minus
their link values), so a round costs one pass over the out-links of the
nodes activated in the round before.

``triggering-set``.  Every node v draws its triggering set T_v when the run
is set up, independently of the other nodes; a link u -> v is "live" if u is
in T_v.  A node becomes active in the round after one of the sources of its
live in-links is active, so the final active set is the set of nodes that
can be reached from the initial nodes over live links (the source's
live-edge view).

The main E2 kernel is not used because its rules add up a single total per
node against a threshold (or toss one coin per link); here the activation
function is chosen per run and the triggering sets of a node are drawn
jointly over its in-links.

One step is one round; every node is activated at most once, so a run does
at most one pass over every link after the set-up.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SetActivationRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

INACTIVE, ACTIVE = 0, 1

#: the activation functions (threshold form) and the distributions of the triggering set
FUNCTIONS: dict[str, tuple[str, ...]] = {
    "threshold-function": ("linear", "independent", "any-neighbour", "all-neighbours", "by-count"),
    "triggering-set": ("independent", "at-most-one", "all-or-none"),
}
WEIGHT_SOURCES = ("inverse-in-degree", "uniform", "edge-weights")
#: functions that need the link values into every node to sum to at most 1
_SUM_BOUNDED = ("linear", "at-most-one")
_SUM_TOL = 1e-9


def link_values(graph: Any, source: str, probability: float) -> NDArray[np.float64]:
    """The value of every stored directed link u -> v (the influence weight
    b_{v,u} or the probability p_{u,v} of the source), in the order of
    ``graph.indices``; an undirected link is stored once per direction."""
    targets = np.asarray(graph.indices, np.int64)
    if source == "edge-weights":
        if graph.weights is None:
            raise ValueError("link weights were asked for as link values but the network has no weights")
        values = np.asarray(graph.weights, np.float64).copy()
        if np.any((values < 0.0) | (values > 1.0)) or not np.all(np.isfinite(values)):
            raise ValueError("link weights used as link values must lie in [0, 1]")
        return values
    if source == "uniform":
        return np.full(targets.size, float(probability))
    # every link counted here ends at its target, so the in-degree is at least 1
    return np.asarray(1.0 / np.asarray(graph.in_degree, np.float64)[targets], np.float64)


def per_node_level(value: Any, n: int, name: str) -> NDArray[np.float64]:
    """``value`` as one number per node (one number is repeated)."""
    arr = np.asarray(value, np.float64)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    if arr.shape != (n,):
        raise ValueError(f"{name} must be one number or one value per node ({n})")
    return arr.copy()


def check_levels(levels: Any) -> NDArray[np.float64]:
    """The table of the ``by-count`` function: entry k is the value for k
    active in-neighbours.  It must start at 0, never decrease and stay in [0, 1]."""
    arr = np.asarray(levels, np.float64).ravel()
    if arr.size == 0 or arr[0] != 0.0:
        raise ValueError("the table of levels must start with 0 (no active neighbour, no activation)")
    if np.any(np.diff(arr) < 0.0) or np.any(arr > 1.0):
        raise ValueError("the table of levels must not decrease and must stay in [0, 1]")
    return arr


class SetActivationEngine(SteppedEngine):
    """Engine E2 for :class:`~unde.spec.SetActivationRule` (see the module docstring)."""

    code = "E2"
    default_max_steps = 10_000_000  # rounds; a cascade needs at most n_nodes rounds
    time_label = "Round"
    allow_directed = True
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SetActivationRule)
        if params[rule.function] not in FUNCTIONS[rule.form]:
            raise ValueError(f"{spec.id}: {rule.function} must be one of {FUNCTIONS[rule.form]}")
        if params[rule.weights] not in WEIGHT_SOURCES:
            raise ValueError(f"{spec.id}: {rule.weights} must be one of {WEIGHT_SOURCES}")
        if not 0.0 <= float(params[rule.probability]) <= 1.0:
            raise ValueError(f"{spec.id}: {rule.probability} is a probability and must lie in [0, 1]")
        level = np.asarray(params[rule.level], np.float64)
        if np.any((level < 0.0) | (level > 1.0)):
            raise ValueError(f"{spec.id}: {rule.level} is a probability and must lie in [0, 1]")
        if rule.levels is not None:
            try:
                check_levels(params[rule.levels])
            except ValueError as exc:
                raise ValueError(f"{spec.id}: {exc}") from None

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, SetActivationRule)
        n = int(graph.n_nodes)
        function = str(params[rule.function])
        targets = np.asarray(graph.indices, np.int64)
        try:
            values = link_values(graph, str(params[rule.weights]), float(params[rule.probability]))
            level = per_node_level(params[rule.level], n, rule.level)
        except ValueError as exc:
            raise ValueError(f"{spec.id}: {exc}") from None
        data: dict[str, Any] = {
            "form": rule.form, "function": function, "values": values, "level": level,
            "targets": targets, "indptr": np.asarray(graph.indptr, np.int64),
            "in_degree": np.asarray(graph.in_degree, np.int64),
            "levels": check_levels(params[rule.levels]) if rule.levels is not None else np.zeros(1),
        }
        if function in _SUM_BOUNDED:
            total = np.bincount(targets, weights=values, minlength=n)
            if np.any(total > 1.0 + _SUM_TOL):
                raise ValueError(f"{spec.id}: with '{function}' the link values into every node must "
                                 f"sum to at most 1 (largest sum {float(total.max()):.6g})")
        if function == "at-most-one":
            # the in-links of every node side by side, with the running sum of their values
            order = np.argsort(targets, kind="stable")
            node = targets[order]
            upper = np.cumsum(values[order])
            start = np.concatenate(([0], np.cumsum(np.bincount(targets, minlength=n))[:-1]))
            base = np.where(start > 0, upper[np.maximum(start, 1) - 1], 0.0)[node] if node.size else upper
            upper = upper - base
            data.update(in_order=order, in_node=node, in_upper=upper, in_lower=upper - values[order])
        return data

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("inactive", "active")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("active", "inactive", "newly active")

    def _live_links(self, c: dict[str, Any], rng: np.random.Generator, n: int) -> NDArray[np.bool_]:
        """Draw the triggering set of every node; entry j says whether link j is live."""
        function = c["function"]
        m = int(c["targets"].size)
        if function == "independent":
            return np.asarray(rng.random(m) < c["values"], np.bool_)
        if function == "all-or-none":
            return np.asarray((rng.random(n) < c["level"])[c["targets"]], np.bool_)
        # at-most-one: one uniform number per node picks the in-link whose interval holds it
        u = rng.random(n)[c["in_node"]]
        live = np.zeros(m, np.bool_)
        live[c["in_order"]] = (c["in_lower"] <= u) & (u < c["in_upper"])
        return live

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = int(state.compiled.graph.n_nodes)
        rng = generator(state.seed)
        start = choose_nodes(init, n, rng)
        codes = np.zeros(n, np.int8)
        codes[start] = ACTIVE
        when = np.full(n, np.nan)
        when[start] = 0.0
        state.codes = codes
        state.data.update(frontier=start, when=when, rounds=0, n_active=int(start.size),
                          n_start=int(start.size), n_new=int(start.size))
        if c["form"] == "triggering-set":
            state.data["live"] = self._live_links(c, rng, n)
        else:
            # uniform on (0, 1]: a node whose function is still 0 never activates
            state.data.update(theta=1.0 - rng.random(n), count=np.zeros(n, np.int64),
                              total=np.zeros(n), log_miss=np.zeros(n))

    def _value(self, c: dict[str, Any], d: dict[str, Any], nodes: NDArray[np.int64]) -> NDArray[np.float64]:
        """f_v of the current set of active in-neighbours, for the given nodes
        (each has at least one active in-neighbour)."""
        function = c["function"]
        if function == "linear":
            return np.asarray(np.minimum(d["total"][nodes], 1.0), np.float64)
        if function == "independent":
            return np.asarray(-np.expm1(d["log_miss"][nodes]), np.float64)
        if function == "any-neighbour":
            return np.asarray(c["level"][nodes], np.float64)
        if function == "all-neighbours":
            return np.asarray(d["count"][nodes] == c["in_degree"][nodes], np.float64)
        levels = c["levels"]
        return np.asarray(levels[np.minimum(d["count"][nodes], levels.size - 1)], np.float64)

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        codes = state.codes
        assert codes is not None
        frontier: NDArray[np.int64] = d["frontier"]
        d["n_new"] = 0
        if frontier.size == 0:
            return "absorbed"
        state.time += 1.0
        lo, hi = c["indptr"][frontier], c["indptr"][frontier + 1]
        length = hi - lo
        total = int(length.sum())
        # the positions, in the link arrays, of all out-links of the frontier
        edge = np.repeat(lo - np.concatenate(([0], np.cumsum(length)[:-1])), length) + np.arange(total)
        edge = edge[codes[c["targets"][edge]] == INACTIVE]
        target = c["targets"][edge]
        if c["form"] == "triggering-set":
            new = np.unique(target[d["live"][edge]])
        else:
            np.add.at(d["count"], target, 1)
            if c["function"] == "linear":
                np.add.at(d["total"], target, c["values"][edge])
            elif c["function"] == "independent":
                with np.errstate(divide="ignore"):
                    np.add.at(d["log_miss"], target, np.log1p(-c["values"][edge]))
            touched = np.unique(target)
            new = touched[self._value(c, d, touched) >= d["theta"][touched]]
        d["frontier"] = new
        if new.size == 0:
            return "absorbed"
        codes[new] = ACTIVE
        d["when"][new] = state.time
        d["n_active"] += int(new.size)
        d["n_new"] = int(new.size)
        d["rounds"] = int(state.time)
        return None

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        n = int(state.compiled.graph.n_nodes)
        return [float(d["n_active"]), float(n - d["n_active"]), float(d["n_new"])]

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        n = int(state.compiled.graph.n_nodes)
        return {"cascade_size": int(d["n_active"]), "active_share": d["n_active"] / n,
                "n_start": int(d["n_start"]), "duration": int(d["rounds"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "activation_round": state.data["when"].copy()}
