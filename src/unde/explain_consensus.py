"""Plain-language explanation of randomized gossip averaging (PM-235), the
distributed subgradient method (PM-290) and the expressed-private opinion
model (PM-268).  Hooked into :mod:`unde.explain`; each function returns
``None`` (or nothing) for rules that are not this module's.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from . import analytic_consensus as results
from .spec import ConsensusSubgradientRule, ExpressedPrivateRule, GossipAveragingRule, ModelSpec

#: the hints do dense linear algebra; larger networks get the general statements only
DENSE_LIMIT = 1000


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if isinstance(rule, GossipAveragingRule):
        return [
            "Every node holds a number. The aim is that all nodes end up holding the average of "
            "the starting numbers, although each node only ever talks to one neighbour at a time.",
            "Every node has a clock that ticks at random moments, all at the same average rate, so "
            "the next tick belongs to a node chosen uniformly at random. When a node's clock ticks "
            "it contacts one of its neighbours, and both replace their numbers by the mean of the "
            "two. Nothing else changes.",
            "The setting 'contact' says how the neighbour is picked. 'natural': any neighbour, "
            "with equal chances (in proportion to the link weights if there are any). "
            "'max-degree': each neighbour with chance 1/(largest degree in the network), so nodes "
            "with few neighbours often contact nobody. 'metropolis': neighbour j with chance "
            "min(1/d_i, 1/d_j), d being the number of neighbours.",
            "An exchange never changes the sum of the two numbers, so the average over the network "
            "stays what it was, and no number ever leaves the range of the starting values.",
            "With 'Random value on every node' each node starts with a number drawn uniformly "
            "between 0 and 1. With chosen nodes those nodes start at 1 and all others at 0.",
            "The time axis counts clock ticks (one step of the display is as many ticks as there "
            "are nodes). A run ends by itself when all numbers agree to rounding; no time limit is "
            "needed. On a network in several parts each part reaches its own average.",
        ]
    if isinstance(rule, ConsensusSubgradientRule):
        return [
            "Every node i has a private cost: the distance |x − c_i| of a common decision x from "
            "its own target c_i. The nodes want the x that makes the sum of all costs smallest "
            "(that is the median of the targets), but no node knows the others' targets.",
            "Every node keeps an estimate of that x. In each round, all at once, a node replaces "
            "its estimate by a weighted average of its own and its neighbours' estimates and then "
            "moves it by the step size α towards its own target (not at all if it is exactly on "
            "the target).",
            "The averaging weights are symmetric: two linked nodes give each other the weight "
            "1/(1 + the larger of their two numbers of neighbours), and a node keeps the rest for "
            "itself. Because of that symmetry every node's cost counts equally in the long run.",
            "The targets are the initial condition: with 'Random value on every node' they are "
            "drawn uniformly between 0 and 1; with chosen nodes those nodes have target 1 and all "
            "others 0. All estimates start at 0.",
            "With a constant step the estimates usually do not settle: they end up moving within a "
            "band whose width is proportional to α around the best x, and the run stops at the "
            "step limit (1000 rounds unless you set another); no time limit is needed. A run ends "
            "by itself only if a round changes no estimate, which happens when as many nodes step "
            "up as down and averaging exactly undoes the steps.",
        ]
    if isinstance(rule, ExpressedPrivateRule):
        return [
            "Every node holds two numbers: a private opinion, what it really thinks, and an "
            "expressed opinion, what it says. Others only ever see the expressed one.",
            "In each round, all at once, a node first updates its private opinion: it takes a "
            "weighted average of its own private opinion (weight: its self-weight) and of the "
            "opinions expressed by the nodes it listens to, and mixes the result with its initial "
            "opinion. The susceptibility λ is the weight of the average; 1 − λ, the stubbornness, "
            "is the weight of the initial opinion.",
            "Then it decides what to say: its new private opinion with weight φ, its resilience, "
            "and the public opinion of the round before with weight 1 − φ, the pressure to "
            "conform.",
            "The public opinion is, by the setting 'public_opinion': 'local', the plain mean of "
            "what the nodes it listens to (and it itself, if its self-weight is above 0) "
            "expressed; 'local-weighted', their mean with the influence weights; 'global', the "
            "mean of what everybody expressed.",
            "On a directed network a link from i to j means that i listens to j. The weight not "
            "kept for itself is shared among the nodes it listens to in proportion to the link "
            "weights.",
            "With 'Random value on every node' the initial opinions are drawn uniformly between 0 "
            "and 1; with chosen nodes those nodes start at 1 and all others at 0. Expressed "
            "opinions start equal to the private ones.",
            "A run ends by itself when no opinion changes any more; no time limit is needed.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not this module's."""
    if isinstance(rule, GossipAveragingRule):
        return [
            "The relative deviation from the average: the distance of the numbers from the "
            "average, divided by the size of the starting numbers. Its mean square falls at least "
            "by the factor second_eigenvalue per clock tick.",
            "The scalar second_eigenvalue: the closer it is to 1, the slower the averaging. Rings "
            "and chains are slow; well-mixed networks are fast.",
            "The scalar average, which stays exactly what it was at the start, and the node value "
            "'value', which ends equal to it everywhere.",
            "The effect of 'contact' on a network with very unequal degrees: 'max-degree' wastes "
            "most ticks of the poorly connected nodes.",
            "The number of clock ticks at the end, compared between networks of the same size.",
        ]
    if isinstance(rule, ConsensusSubgradientRule):
        return [
            "The cost at the mean estimate minus the least possible cost: it falls to about zero "
            "and then stays within a small band.",
            "The largest distance of an estimate from the mean estimate: the disagreement left "
            "between the nodes. It is proportional to the step size and larger on poorly "
            "connected networks.",
            "The scalars optimum_low and optimum_high (the best decisions: the median of the "
            "targets, an interval when the number of nodes is even) against mean_estimate.",
            "The effect of the step size α: a tenth of the step gives a tenth of the error but "
            "needs ten times as many rounds.",
            "The node values 'estimate' and 'target': a node's estimate is drawn a little towards "
            "its own target.",
        ]
    if isinstance(rule, ExpressedPrivateRule):
        return [
            "The spread of the private opinions against the spread of the expressed ones: people "
            "agree more in what they say than in what they think.",
            "The mean gap between private and expressed opinion, which does not vanish as long as "
            "there is both stubbornness (λ below 1) and pressure to conform (φ below 1).",
            "The node values 'private_opinion', 'expressed_opinion' and 'gap': nodes whose "
            "private opinion is far from the public opinion hide the most.",
            "Susceptibility 1 for everybody: all opinions, private and expressed, end in "
            "agreement. Resilience 1 for everybody: everybody says what it thinks (the "
            "Friedkin–Johnsen model).",
            "One chosen node on a complete network, with susceptibility 0 and resilience 1 for all "
            "the others (given as one value per node): the source's reading of Asch's conformity "
            "experiment.",
        ]
    return None


def _fmt(x: float) -> str:
    return f"{x:.4g}"


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the results of the sources say about the chosen parameters."""
    rule = spec.rule
    if getattr(graph, "kind", "none") != "static" or graph.n_nodes < 2:
        return []
    try:
        if isinstance(rule, GossipAveragingRule):
            return _gossip_hints(rule, graph, p)
        if isinstance(rule, ConsensusSubgradientRule):
            return _subgradient_hints(rule, graph, p)
        if isinstance(rule, ExpressedPrivateRule):
            return _opinion_hints(rule, graph, p)
    except (ValueError, TypeError, KeyError):
        return []  # refused by the parameter check; nothing to say
    return []


def _parts(graph: Any, strong: bool = False) -> int:
    count, _ = connected_components(sp.csr_array(graph.to_scipy()), directed=strong,
                                    connection="strong" if strong else "weak")
    return int(count)


def _gossip_hints(rule: GossipAveragingRule, graph: Any, p: dict[str, Any]) -> list[str]:
    from .engines.e3_consensus import contact_probabilities

    n = int(graph.n_nodes)
    out = ["The average of the numbers never changes, and the expected numbers after k clock ticks "
           "are W^k times the starting numbers, W being the mean averaging matrix (exact, the "
           "source's Eqs. 9 and 25)."]
    if _parts(graph) > 1:
        out.append("This network is in several parts: each part reaches its own average, and the "
                   "numbers of the whole network do not agree in the end.")
        return out
    if n > DENSE_LIMIT:
        return out
    lam2 = results.gossip_second_eigenvalue(contact_probabilities(graph, str(p[rule.contact])))
    if not 0.0 < lam2 < 1.0:
        return out
    low, high = results.gossip_averaging_time_bounds(lam2, 0.01)
    out.append(f"The second eigenvalue of W on this network is {lam2:.6g}: the mean squared deviation "
               "from the average falls at least by that factor per clock tick (the source's "
               "Eq. 30).")
    out.append(f"The number of clock ticks after which the relative deviation is below 0.01 with "
               f"probability 0.99, whatever the starting numbers, lies between {_fmt(low)} and "
               f"{_fmt(high)} (the source's Theorem 3), that is between {_fmt(low / n)} and "
               f"{_fmt(high / n)} ticks per node.")
    return out


def _subgradient_hints(rule: ConsensusSubgradientRule, graph: Any, p: dict[str, Any]) -> list[str]:
    alpha = float(p[rule.step])
    n = int(graph.n_nodes)
    out = [f"The mean of all estimates moves by exactly α times the mean of the nodes' subgradients "
           f"in every round (the source's Eq. 23), so by at most α = {_fmt(alpha)} per round: "
           "starting from 0 it needs at least (distance to the best decision)/α rounds.",
           "The source's Proposition 3 bounds the distance of every estimate from the mean estimate "
           "by a constant times α, and the cost of the time-averaged estimates by the least cost "
           "plus a term that falls as 1/(α × rounds) plus a constant times α. Both constants grow "
           "very fast with the size of the network and are far above what a run shows."]
    if _parts(graph) > 1:
        out.append("This network is in several parts: each part finds the median of its own "
                   "targets, and the source's result does not apply to the whole.")
    degree = np.diff(graph.indptr)
    if n <= 12 and degree.max() > 0:
        bound = results.subgradient_disagreement_bound(alpha, 1.0, n, 1.0 / (float(degree.max()) + 1.0))
        out.append(f"Here that bound on the distance from the mean estimate is {_fmt(bound)}.")
    return out


def _opinion_hints(rule: ExpressedPrivateRule, graph: Any, p: dict[str, Any]) -> list[str]:
    from .engines.e3_consensus import influence_matrices

    n = int(graph.n_nodes)
    lam = np.broadcast_to(np.asarray(p[rule.susceptibility], np.float64), (n,))
    phi = np.broadcast_to(np.asarray(p[rule.resilience], np.float64), (n,))
    own, _off, _ = influence_matrices(graph, p[rule.self_weight], str(p[rule.public]))
    inside = bool(np.all((lam > 0) & (lam < 1) & (phi > 0) & (phi < 1)))
    connected = _parts(graph, strong=True) == 1
    aperiodic = bool(np.any(own > 0.0))
    out: list[str] = []
    if inside and connected and aperiodic:
        out.append("The conditions of the source's Theorem 1 hold (every node can be reached from "
                   "every other along the links, some self-weight is above 0, and λ and φ lie "
                   "strictly between 0 and 1): the opinions converge, and the limits do not depend "
                   "on how the expressed opinions start.")
        out.append("Unless all initial opinions are equal, the highest final expressed opinion "
                   "is below the highest final private one, which is below the highest initial "
                   "opinion, and likewise from below (the source's Theorem 2): expressed opinions "
                   "are closer together than private ones.")
        if p[rule.public] == "global":
            kappa = results.expressed_private_kappa(phi)
            out.append(f"With the global public opinion the spread of the final private opinions is "
                       f"at least the spread of the final expressed ones divided by "
                       f"κ = {_fmt(kappa)} (the source's Corollary 2).")
    else:
        why = []
        if not connected:
            why.append("some node cannot be reached from some other along the links")
        if not aperiodic:
            why.append("all self-weights are 0, so opinions may alternate")
        if not inside:
            why.append("some λ or φ is 0 or 1")
        out.append("The source's Theorem 1 is not stated for this case (" + "; ".join(why) + "); "
                   "the opinions may still converge.")
    if bool(np.all(lam == 1.0)) and bool(np.all((phi > 0) & (phi < 1))) and connected and aperiodic:
        out.append("With susceptibility 1 for everybody all private and expressed opinions end at "
                   "one common value (the source's Corollary 1).")
    if bool(np.all(phi == 1.0)):
        out.append("With resilience 1 for everybody each node expresses its private opinion, and "
                   "the model is the Friedkin–Johnsen model (the source's Remark 2).")
    return out


def blocking(spec: ModelSpec, rule: Any, graph: Any, p: dict[str, Any], max_time: float | None) -> list[str]:
    """What stops a run of one of these models before it starts and depends on
    the network as well as on the parameters (nodes without links for the
    pairwise averaging; a list of per-node numbers of the wrong length for the
    opinion model), as sentences for the check an interface makes.  Empty for
    every other model."""
    if not isinstance(rule, (GossipAveragingRule, ConsensusSubgradientRule, ExpressedPrivateRule)):
        return []
    if getattr(graph, "kind", "none") != "static" or not graph.n_nodes:
        return []
    from .engines import engine_for
    from .engines.stepped import SteppedEngine

    engine = engine_for(spec.engine, rule)
    assert isinstance(engine, SteppedEngine)
    if graph.directed and not engine.allows_directed(rule):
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
