"""Plain-language explanation of distributed asynchronous shortest paths
(PM-300).  Hooked into :mod:`unde.explain`; each function returns ``None``
(or nothing) for rules that are not this module's.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic_control as results
from .spec import DistributedShortestPathRule, ModelSpec

#: the hint counts rounds by iterating; larger networks get the general statements
ROUNDS_LIMIT = 20_000


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, DistributedShortestPathRule):
        return None
    return [
        "One node is the destination. Every node keeps an estimate of the length of its shortest "
        "route to the destination, and remembers the last estimate it heard from each neighbour.",
        "A link from node i to node j means that i can send traffic through j; on a network "
        "without directions every link works both ways. The length of a link is its weight, or 1 "
        "if the network has no weights.",
        "Two things happen, over and over. A transmission: a node tells one neighbour its current "
        "estimate. A computation: a node looks at what each neighbour last said, adds the length "
        "of the link to that neighbour, and takes the smallest total as its new estimate. The "
        "destination always has the estimate 0.",
        "Time counts rounds. In one round every link carries one transmission in each direction "
        "it has, and every node computes once. With the order 'synchronous' all transmissions come "
        "first and then all nodes compute; with 'random' these events happen in a random order, "
        "so nodes often compute with out-of-date information.",
        "The setting 'start' gives the estimates at the beginning: 'infinite' (nobody knows a "
        "route yet, except the destination) or 'zero' (everybody believes the destination is at "
        "distance 0, which is too low).",
        "A run ends by itself when nothing can change any more: every node has heard the current "
        "estimate of every neighbour and no computation would give a different value. No time "
        "limit is needed.",
        "If some node has no route to the destination at all, its estimate stays infinite when "
        "the start is 'infinite'; when the start is 'zero' its estimate keeps growing for ever "
        "and the run stops at the step limit.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, DistributedShortestPathRule):
        return None
    return [
        "Nodes with the correct distance: it rises to the number of nodes, whatever the order of "
        "events and from either start.",
        "From the start 'infinite' no estimate is ever too low; from the start 'zero' none is ever "
        "too high. The estimates close in on the true distances from one side.",
        "The scalar rounds_to_correct: with 'synchronous' and the start 'infinite' it is the "
        "largest number of links on a shortest route, never more than the number of nodes minus 1.",
        "The start 'zero' on a network with unequal link weights: the estimates creep upwards by "
        "the smallest link lengths, and the number of rounds depends on the lengths, not only on "
        "the shape of the network.",
        "'random' against 'synchronous': the same final distances, after a different number of "
        "rounds and estimate changes.",
        "The node values 'estimate', 'distance' (the true shortest distance, computed separately "
        "for comparison) and 'next_hop' (the neighbour a node would route through).",
    ]


def _fmt(x: float) -> str:
    return f"{x:.4g}"


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the source's results say about the chosen network and parameters."""
    rule = spec.rule
    if not isinstance(rule, DistributedShortestPathRule):
        return []
    if getattr(graph, "kind", "none") != "static" or graph.n_nodes < 1:
        return []
    try:
        destination = int(float(p[rule.destination]))
        start = str(p[rule.start])
        if not 0 <= destination < graph.n_nodes or start not in ("infinite", "zero"):
            return []
        if graph.weights is not None and graph.weights.size and float(graph.weights.min()) <= 0.0:
            return []
        true = results.shortest_distances_to(graph, destination)
    except (ValueError, TypeError, KeyError):
        return []  # refused by the parameter check; nothing to say
    n = int(graph.n_nodes)
    reachable = np.isfinite(true)
    lost = n - int(reachable.sum())
    out = []
    if lost == 0:
        out.append(f"Every node has a route to node {destination}; the longest of the shortest "
                   f"distances is {_fmt(float(true.max()))}. The estimates reach the true distances "
                   "after finitely many rounds, in any order of events (Proposition 2 of the source).")
    elif start == "infinite":
        out.append(f"{lost} of the {n} nodes have no route to node {destination}. The source "
                   "assumes there are none. Their estimates stay infinite; the others reach their "
                   "true distances.")
    else:
        out.append(f"{lost} of the {n} nodes have no route to node {destination}. The source "
                   "assumes there are none. From the start 'zero' their estimates grow for ever, so "
                   "the run does not end by itself and stops at the step limit.")
    if start == "infinite":
        if n <= ROUNDS_LIMIT:
            k = results.bellman_ford_rounds(graph, destination)
            out.append(f"From the start 'infinite' and with the order 'synchronous' the estimates "
                       f"are correct after {k} rounds, the largest number of links on a shortest "
                       f"route (the source's bound is the number of nodes, {n}); the run ends one "
                       "round later, when every node has also heard the final values.")
        else:
            out.append("From the start 'infinite' and with the order 'synchronous' the estimates "
                       "are correct after as many rounds as the largest number of links on a "
                       "shortest route, at most the number of nodes.")
    else:
        out.append("From the start 'zero' the number of rounds depends on the link lengths: an "
                   "estimate rises by one link length per round until it meets the true distance "
                   "(the source's remark after Proposition 2).")
    return out


def blocking(spec: ModelSpec, rule: Any, graph: Any, p: dict[str, Any], max_time: float | None) -> list[str]:
    """What stops a run of this model before it starts and is found only when
    the engine prepares the run (a destination that is not a node of the
    network, link weights that are not positive), as sentences for the check
    an interface makes.  Empty for every other model."""
    if not isinstance(rule, DistributedShortestPathRule):
        return []
    from .engines import engine_for
    from .engines.stepped import SteppedEngine

    engine = engine_for(spec.engine, rule)
    assert isinstance(engine, SteppedEngine)
    if getattr(graph, "kind", "none") not in engine.substrate_kinds:
        return []  # reported by the general check of the network
    try:
        engine.check_params(spec, p, rule)
    except ValueError:
        return []  # reported by the general parameter check
    try:
        engine._check(spec, graph, p, rule)
    except ValueError as exc:
        return [str(exc).removeprefix(f"{spec.id}: ").capitalize() + "."]
    return []
