"""Explanations for three walk models: the continuous-time quantum walk
(PM-148) and the non-backtracking random walk (PM-167), both run by engine E3,
and the rotor walk (PM-321), run by engine E1.

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic
from .spec import LinearRule, ModelSpec, RotorWalkRule
from .substrates import metrics

#: above this size the hints skip anything that needs a full eigendecomposition or inverse
_HINT_NODES = 600


def _mine(rule: Any) -> bool:
    return isinstance(rule, RotorWalkRule) or (isinstance(rule, LinearRule) and (rule.coherent or rule.no_return))


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if not _mine(rule):
        return None
    if isinstance(rule, RotorWalkRule):
        out = [
            "Every node keeps an arrow that points along one of its links. The links of a node are "
            "numbered in the order of the nodes they lead to.",
            "A single walker sits on one node. At every step it first turns the arrow of its node "
            "to the next link (after the last link comes the first again) and then moves along "
            "the arrow. So a node sends the walker out by its links in strict rotation.",
            "Nothing is random except the start: the walker's first node and, with the 'random' "
            "setting, where the arrows point at the beginning.",
        ]
        if rule.sink is None:
            out += [
                "At first the walker wanders back and forth and rearranges the arrows. Sooner or "
                "later it falls into a circuit that uses every link exactly once in each direction "
                "(an Euler circuit) and then repeats that circuit for ever.",
                "The run ends when the walker has completed such a circuit once, or at the step "
                "limit if that comes first.",
            ]
        else:
            out += [
                "Some nodes are sinks. A walker that arrives at a sink leaves the network, and a "
                "new walker is put on a node drawn at random from the others. The arrows stay as "
                "the last walker left them.",
                "After a while the arrows always form a tree that leads from every node to a sink. "
                "All such trees then come up equally often.",
                "The run has no end of its own: it stops at the step limit.",
            ]
        return out
    assert isinstance(rule, LinearRule)
    if rule.coherent:
        g = spec.param(rule.rate).symbol if rule.rate else "1"
        return [
            "A quantum particle is placed on one node. Every node holds a complex number, the "
            "amplitude; at the start it is 1 on that node and 0 elsewhere.",
            f"The amplitudes change in continuous time under a Hamiltonian equal to {g} times the "
            "connectivity matrix of the network: a node's number of links on the diagonal and −1 "
            "for every link. This is the equation of ordinary diffusion with the rate multiplied "
            "by the imaginary unit, so amplitudes rotate and interfere instead of levelling out.",
            "The probability of finding the particle on a node is the squared size of that node's "
            "amplitude. The run reports these probabilities; they always add up to 1.",
            "Unlike a random walk the probabilities never settle: they keep oscillating, and their "
            "long-run averages still depend on where the particle started.",
            "There is no randomness: the same start always gives the same result. The solution is "
            "computed exactly at the requested times, not by small time steps.",
            "A run has no end of its own: set a time limit (max_time).",
        ]
    if rule.mode == "walker":
        return [
            "A single walker sits on one node. At its first step it moves to one of the neighbours "
            "of that node, each being equally likely.",
            "At every later step it moves to one of the neighbours of its node other than the one "
            "it has just come from, each of them being equally likely. It never goes straight "
            "back along the link it has just used.",
            "Every node needs at least two neighbours, so that there is always a way on.",
            "The run records where the walker has been. It has no end of its own and stops at the "
            "step limit.",
        ]
    return [
        "This follows the probabilities of the non-backtracking walk exactly instead of sampling "
        "one walker. Because the next step depends on the link just used, a probability is kept "
        "for every link in each direction.",
        "At the first iteration the start probability of a node is shared equally among its links. "
        "At every later iteration the probability on a link from u to v is passed on in equal "
        "shares to the links from v to its neighbours other than u.",
        "The value reported for a node is the probability that the walker is on it. The total "
        "stays 1.",
        "There is no randomness. The run ends when the probabilities stop changing (to within "
        "numerical precision) or at the iteration limit.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if not _mine(rule):
        return None
    if isinstance(rule, RotorWalkRule):
        if rule.sink is None:
            return [
                "The number of moves since the walker last repeated a link in the same direction. "
                "It climbs and falls back while the arrows are still being organised, and the run "
                "ends when it reaches the number of links counted in both directions.",
                "The number of nodes visited so far: on a line it grows as the square root of the "
                "number of steps, slower than for a random walk.",
                "How many steps passed before the final circuit began.",
            ]
        return [
            "The number of walkers that have left, and the number of moves each one made before "
            "it left (the list of events of a single run).",
            "The mean number of moves per walker: once the arrows form a tree it fluctuates around "
            "a value fixed by the network and the sinks.",
            "Per node: where its arrow points at the end, and how often the walkers left it.",
        ]
    assert isinstance(rule, LinearRule)
    if rule.coherent:
        return [
            "The largest and smallest probability over time and their spread: they oscillate and "
            "do not settle, unlike in the 'classical' variant, where every node tends to the same "
            "value.",
            "The probability on the start node (the return probability): how fast it first falls "
            "shows how quickly the particle spreads; on a star it stays high for ever.",
            "The total over all nodes, which should stay 1.",
        ]
    if rule.mode == "walker":
        return [
            "Nodes visited at least once: the walker reaches new nodes sooner than an ordinary "
            "random walker, which wastes steps going back.",
            "How often each node was visited. In an ensemble, the largest number of visits to any "
            "one node: it stays smaller than for the ordinary random walk.",
            "Where the walker ended.",
        ]
    return [
        "Smallest, largest and spread (standard deviation) of the node probabilities over time: "
        "how fast they approach the long-run values is the mixing rate.",
        "The total over all nodes, which should stay 1.",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to known results (empty for other models)."""
    rule = spec.rule
    out: list[str] = []
    if not _mine(rule) or getattr(graph, "kind", "none") != "static" or graph.n_nodes < 2:
        return out
    n = int(graph.n_nodes)
    if isinstance(rule, RotorWalkRule):
        if graph.weights is not None or int(graph.out_degree.min()) < 1 or not metrics.is_connected(graph):
            return out
        if graph.directed and np.any(graph.out_degree != graph.in_degree):
            return out
        out.append(f"On this network the walker ends in a circuit of {analytic.rotor_circuit_length(graph)} "
                   "moves that uses every link once in each direction, whatever the start (exact).")
        sink = np.asarray(p[rule.sink or "sink"], dtype=float).ravel() if "sink" in p else np.zeros(0)
        if n <= _HINT_NODES and sink.size and sink.size < n and sink.max() < n and np.all(sink == np.floor(sink)) \
                and sink.min() >= 0:
            nodes = sink.astype(np.int64)
            delta, _ = analytic.rotor_toppling_matrix(graph, nodes)
            sign, logdet = np.linalg.slogdet(delta)
            if sign > 0:
                moves = float(analytic.rotor_mean_moves(graph, nodes).mean())
                count = (f"{round(float(np.exp(logdet)))}" if logdet < 30
                         else f"about 10^{logdet / np.log(10):.1f}")
                out.append(f"'open' variant with these sink nodes: once the arrows form a tree a walker "
                           f"makes {moves:.4g} moves on average before it leaves, and {count} arrow "
                           "configurations recur, all equally often (exact: the source's Eq. 4 and "
                           "the determinant of its matrix Δ).")
        return out
    assert isinstance(rule, LinearRule)
    if graph.directed or graph.weights is not None:
        return out
    if rule.coherent:
        if n <= _HINT_NODES:
            average, bound = analytic.ctqw_long_time_return(graph)
            out.append(f"Long-run average of the probability of being back on the start node, averaged "
                       f"over all start nodes: {average:.3g} (exact for this network; from the "
                       f"eigenvalues alone it is at least {bound:.3g}). A classical random walk tends "
                       f"to 1/N = {1 / n:.3g}.")
        else:
            out.append("Time is measured in units of 1/γ: doubling γ halves every time scale and "
                       "changes nothing else.")
        return out
    degree = np.asarray(graph.out_degree)
    if int(degree.min()) < 2:
        return out
    if np.all(degree == degree[0]) and n <= _HINT_NODES:
        d, lam = analytic.regular_graph_spectrum(graph)
        if d >= 3 and lam < d - 1e-9:
            fast = analytic.nonbacktracking_mixing_rate(d, lam)
            slow = analytic.simple_walk_mixing_rate(d, lam)
            out.append(f"Mixing rate on this {d}-regular network: {fast:.3g} for the non-backtracking "
                       f"walk against {slow:.3g} for the ordinary random walk (the source's Theorem "
                       "1.1; exact). The distance from the uniform distribution shrinks by about "
                       "this factor per step, so smaller is faster.")
        elif d >= 3:
            out.append("This regular network is not connected or is bipartite: the walk does not "
                       "approach the uniform distribution.")
        else:
            out.append("Every node has two neighbours: the walker just goes round in one direction "
                       "and never mixes.")
    else:
        out.append("In the long run the walker is on a node in proportion to the node's number of "
                   "links, as for the ordinary random walk (every directed link is used equally "
                   "often). The source's formula for the mixing rate is for regular networks only.")
    return out
