"""Plain-language explanation of the public goods game on networks (PM-115).
Hooked into :mod:`unde.explain`; each function returns ``None`` (or nothing)
for rules that are not this module's.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic_spatialgames as results
from .spec import GroupGameImitationRule, ModelSpec


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, GroupGameImitationRule):
        return None
    defector, cooperator = rule.states
    return [
        f"Every node is an individual that is a {cooperator} or a {defector}. The initially chosen "
        f"nodes are {cooperator}s (the source starts with half of the nodes, chosen at random).",
        "Every node and its neighbours form a group, and every group plays one public goods game "
        "per generation. A node with k neighbours therefore plays k + 1 games: the one of its own "
        "group and one in the group of each neighbour. Well connected nodes play more games, in "
        "larger groups.",
        f"In each game the {cooperator}s of the group pay into a common pot, the pot is multiplied "
        f"by r and shared equally among all members of the group, {defector}s included. A node's "
        "payoff is what it receives in all its games minus what it paid.",
        f"With contribution 'per-game' a {cooperator} pays c in every game it plays, so well "
        f"connected nodes pay more in total. With 'per-individual' every {cooperator} pays c in "
        "total, split equally over its k + 1 games.",
        "Then all nodes update at the same time. Each node picks one of its neighbours at random. "
        "If the neighbour's payoff is higher, the node takes over the neighbour's strategy with "
        "probability (difference of the two payoffs) / M; otherwise it keeps its own.",
        "M makes that ratio a probability. With normalisation 'pair' it is the largest difference "
        "the payoffs of these two nodes could have, whatever everybody plays; with 'population' "
        "it is the largest such value over all links, so the same for every pair. The source "
        "describes M in words only; 'pair' is the closest reading of them, 'population' an "
        "alternative, and the two give different results.",
        "The run ends when no node has a better-paid neighbour with the other strategy, in "
        "particular when all nodes play the same. Otherwise it stops at the step limit (102,000 "
        "generations unless you set another: the source's 100,000 plus the 2,000 it averages "
        "over). No time limit is needed. Link weights are ignored and the network must be "
        "undirected.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, GroupGameImitationRule):
        return None
    defector, cooperator = rule.states
    return [
        f"The number of {cooperator}s over time. From an even start it usually falls first; then "
        f"it either reaches zero or recovers as {cooperator}s on well connected nodes win back "
        "their neighbours.",
        "The scalar average_cooperator_fraction: the share of cooperators averaged over the last "
        "2,000 generations of the run, the quantity the source plots.",
        "The node value 'payoff', the wealth of each node. When everybody cooperates it is equal "
        "for all on a regular network and very unequal on a network with hubs.",
        "The effect of the contribution model on a network with hubs: with 'per-individual' "
        "cooperation survives at much lower r than with 'per-game'. On a regular network the "
        "two give the same run.",
        "The effect of r: below some value cooperators die out, above it they take over most of "
        "the network. The scalar renormalised_factor is r divided by the mean group size, the "
        "source's η; in a well-mixed population the change would be at η = 1.",
        f"Which nodes still hold {defector} at the end of a run in which {cooperator}s dominate: "
        "mostly nodes with few links.",
    ]


def _fmt(x: float) -> str:
    return f"{x:.4g}"


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the results of the source say about the chosen parameters."""
    rule = spec.rule
    if not isinstance(rule, GroupGameImitationRule):
        return []
    if getattr(graph, "kind", "none") != "static" or graph.n_nodes < 2:
        return []
    try:
        r, c = float(p[rule.enhancement]), float(p[rule.cost])
        mode = str(p[rule.contribution])
    except (ValueError, TypeError, KeyError):
        return []
    degree = np.diff(np.asarray(graph.indptr)).astype(np.float64)
    if not degree.sum() > 0.0:
        return []
    n = int(graph.n_nodes)
    z = float(degree.mean())
    eta = results.public_goods_renormalised_factor(r, z)
    out = [f"The mean degree of this network is {_fmt(z)}, so the mean group has {_fmt(z + 1)} members "
           f"and the renormalised enhancement factor is η = r / (z + 1) = {_fmt(eta)}. In an infinite "
           "well-mixed population with groups of that size cooperation would win only for η above 1 "
           "(the source's text to Fig. 2)."]
    small = int(np.count_nonzero(degree + 1.0 < r))
    if small:
        out.append(f"{small} of the {n} groups have fewer than r members: in those a contribution "
                   "returns more than it costs to the one who pays it, so the dilemma is relaxed "
                   "there (the source's remark on groups with r / (k + 1) above 1).")
    else:
        out.append("Every group has at least r members: in every single game a contribution "
                   "returns less than it costs to the one who pays it, so defecting pays in each "
                   "game taken alone.")
    paid = float(n) if mode == "per-individual" else float(n + degree.sum())
    out.append(f"If everybody cooperates the payoffs add up to (r − 1) × all that is paid = "
               f"{_fmt((r - 1.0) * c * paid)} (exact); if nobody does, all payoffs are 0.")
    if np.all(degree == degree[0]):
        out.append("All nodes have the same degree: the two contribution models give the same "
                   "run, and with everybody cooperating all payoffs are equal (the source's "
                   "Fig. 4).")
    else:
        hub = int(degree.max())
        if mode == "per-individual" and hub >= 2:
            out.append(f"The best connected node has {hub} neighbours. If its neighbours had no "
                       f"other links (a star), a lone cooperator on it would earn more than they "
                       f"do for r above 2 / (1 − 2 / {hub + 1}) = "
                       f"{_fmt(results.public_goods_star_threshold(hub + 1))}; the more neighbours, "
                       "the lower that value (the source's Supplementary Information).")
    out.append("The source's simulations (Fig. 2: 1,000 nodes, mean degree 4, half cooperators at "
               "the start): cooperators pass one half at η about 0.7 on a regular ring, at about "
               "0.6 on a scale-free network with a fixed cost per game, and between 0.35 and 0.4 "
               "with a fixed cost per individual. Measured here with normalisation 'pair': between "
               "0.75 and 0.8, between 0.6 and 0.65, and between 0.35 and 0.4; with 'population': "
               "between 0.7 and 0.75, between 0.55 and 0.6, and at about 0.25 (see the model's "
               "notes).")
    return out
