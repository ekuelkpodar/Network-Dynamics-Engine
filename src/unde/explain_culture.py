"""Plain-language explanation of Axelrod's culture model (PM-050),
absolute-threshold contagion (PM-021) and Schelling's segregation model on a
board (PM-113).  Hooked into :mod:`unde.explain`; each function returns
``None`` (or nothing) for rules that are not this module's.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic_culture as results
from .spec import ActivationRule, FeatureCopyRule, ModelSpec, RelocationRule

#: average numbers of stable regions printed in Table 2 of Axelrod (1997):
#: 10 x 10 sites, four neighbours, ten runs per cell; keys are (features, traits)
AXELROD_TABLE_2 = {(5, 5): 1.0, (5, 10): 3.2, (5, 15): 20.0, (10, 5): 1.0, (10, 10): 1.0, (10, 15): 1.4,
                   (15, 5): 1.0, (15, 10): 1.0, (15, 15): 1.2}


def _counts(rule: Any) -> bool:
    return isinstance(rule, ActivationRule) and rule.threshold_counts


def _fmt(x: float) -> str:
    return f"{x:.4g}"


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if isinstance(rule, FeatureCopyRule):
        return [
            "Every node is a site (a village) with a culture: a list of F features, each holding one "
            "of q alternative traits. The run starts with every trait drawn at random, independently.",
            "One event: a site is picked at random, then one of its neighbours at random. The two "
            "interact with a probability equal to their cultural similarity, the share of features on "
            "which they have the same trait. If they interact, a feature on which they differ is "
            "picked at random and the picked site takes the neighbour's trait on it. Only the picked "
            "site changes. Two sites that share nothing never interact, and two identical sites have "
            "nothing to exchange.",
            "Events happen one at a time. A step of the run is N events, N being the number of sites: "
            "one event per site on average.",
            "A cultural region is a connected set of sites with identical cultures. A cultural zone is "
            "a connected set in which neighbouring sites share at least one feature, so that they can "
            "still influence each other.",
            "The run ends when every pair of neighbours is either identical or shares nothing: no "
            "further change is possible, and the regions left are the stable regions. No time limit is "
            "needed; a run that has not ended after 200,000 events per site stops at the step limit.",
            "In Python an explicit start can be given as initial values: the traits of every site in "
            "turn, numbered from 0.",
        ]
    if _counts(rule):
        assert isinstance(rule, ActivationRule)
        return [
            "Every node is either inactive or active. An active node stays active.",
            "An inactive node becomes active once at least a of its neighbours are active. The number "
            "counts, not the share: inactive neighbours do not hold a node back, however many they are. "
            "On a directed network the neighbours that count are those with a link to the node.",
            "With a = 1 a single contact is enough (a simple contagion, like information or a disease). "
            "With a of 2 or more the node needs several different sources (a complex contagion), and "
            "one long-range tie to an active node does nothing by itself.",
            "With seeding 'node-and-neighbours' every initially chosen node is active together with "
            "all the nodes it has a link to; with 'node' only the chosen nodes are. By default one "
            "node is chosen at random.",
            "Activation proceeds in rounds: in every round all nodes that have enough active "
            "neighbours switch on together. The source takes the nodes one at a time in random order "
            "instead; the nodes that end up active are the same for any order, the number of rounds "
            "is not the source's number of time steps.",
            "The run ends when a round activates nobody. No time limit is needed.",
        ]
    if isinstance(rule, RelocationRule):
        return [
            "There is no network: a board of rows x columns squares with sides and corners. Each "
            "square is vacant or holds one individual of one of two groups. The run starts with the "
            "individuals placed at random.",
            "The neighbours of an individual are the occupants of the eight surrounding squares (five "
            "along an edge, three in a corner). Vacant squares count for nothing.",
            "An individual with k neighbours is content if at least min_like[k] of them belong to its "
            "own group (by default half of them, rounded up). With no neighbours at all it is content.",
            "A discontent individual moves to the nearest vacant square at which it would be content, "
            "the distance being the number of squares travelled horizontally and vertically. If "
            "several such squares are equally near, one is drawn at random. If no vacant square would "
            "satisfy it, it stays where it is.",
            "A step of the run is a round: those discontent at its start take their turns in the "
            "chosen order (row by row, from the centre outwards, or at random). Someone who has become "
            "content by the time of the turn does not move; those who become discontent during the "
            "round have their turn in the next one.",
            "The run ends when nobody is discontent, or when a round passes without a move because "
            "those still discontent have nowhere to go. No time limit is needed.",
            "In Python an explicit board can be given as initial values, row by row: 0 for a vacant "
            "square, 1 and 2 for the two groups.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, in words, or ``None``."""
    if isinstance(rule, FeatureCopyRule):
        return [
            "Regions: the number of connected sets of sites with identical cultures. At the end of a "
            "run this is the number of stable regions, the source's measure of how much diversity "
            "survives.",
            "Zones: the number of connected sets within which neighbours can still interact. Zones "
            "settle early; the number of zones is an early sign of how many regions will remain.",
            "Links that can still change: pairs of neighbours that share some but not all features. "
            "The run is over when there are none.",
            "Last change (events per site): the time to stability. It grows roughly in proportion to "
            "the number of sites.",
            "Across many runs the number of stable regions varies widely; look at its distribution.",
        ]
    if _counts(rule):
        return [
            "Nodes ever reached (cascade size): how many nodes ended active, the initial ones included.",
            "Rounds until nothing changed.",
            "Across many runs a contagion that needs two or more sources either takes over almost "
            "the whole network or stays near where it started; the share of runs that take over says "
            "more than the average size.",
        ]
    if isinstance(rule, RelocationRule):
        return [
            "Discontent: how many individuals have fewer neighbours of their own group than they want.",
            "Share of neighbours of own group: of all neighbour pairs counted from each individual, the "
            "share within the same group; about one half on a random board with equal groups. The "
            "run also reports it for each group and as it was at the start.",
            "Share with no neighbour of the other group: individuals all of whose neighbours are their "
            "own group.",
            "Moves, rounds with moves and the number of individuals that moved at least once.",
            "Neighbours per individual in each group: the group that ends more tightly packed has more.",
        ]
    return None


def _contagion_hints(graph: Any, p: dict[str, Any]) -> list[str]:
    a = np.asarray(p["a"], np.float64)
    out: list[str] = []
    if a.ndim == 0 and float(a) == 1.0:
        out.append("With a = 1 the contagion reaches every node that can be reached from the initial "
                   "ones along the links (exact).")
    if getattr(graph, "kind", "none") != "static" or graph.n_nodes < 1:
        return out
    degree = np.asarray(graph.in_degree, np.int64)
    need = np.broadcast_to(a, degree.shape)
    never = int(np.count_nonzero(degree < need))
    if never:
        out.append(f"{never} of the {graph.n_nodes} nodes have fewer neighbours than they need and can "
                   "be active only if they are active at the start (exact).")
    else:
        out.append("Every node has at least as many neighbours as it needs, so none is excluded from the "
                   "outset (exact). Whether the contagion spreads depends on how neighbourhoods overlap.")
    if a.ndim == 0 and not graph.directed and degree.size and int(degree.min()) == int(degree.max()):
        z, need_all = int(degree[0]), int(float(a))
        if z >= 2 and z % 2 == 0:
            r = results.ring_bridge_redundancy(need_all, z)
            if r < 0:
                out.append(f"If this network is a ring lattice of degree {z}: a contagion with a = "
                           f"{need_all} cannot travel along it, because a exceeds z/2 = {z // 2} "
                           "(the source's Eq. 6).")
            else:
                out.append(f"If this network is a ring lattice of degree {z}: the contagion travels "
                           f"along it, and a share R = {_fmt(r)} of the ties between neighbouring "
                           "neighbourhoods could be rewired without stopping it (the source's Eq. 6).")
        radius = (np.sqrt(1.0 + z) - 1.0) / 2.0
        if radius >= 1 and abs(radius - round(radius)) < 1e-9:
            limit = results.moore_lattice_critical_threshold(round(radius))
            verdict = "spreads" if need_all <= limit else "does not spread"
            out.append(f"If this network is a square lattice with Moore neighbourhoods of radius "
                       f"{round(radius)} (degree {z}): a contagion started from a node and its "
                       f"neighbours spreads up to a = {limit} (the source's footnote 15), so a = "
                       f"{need_all} {verdict}.")
    return out


def _culture_hints(rule: FeatureCopyRule, graph: Any, p: dict[str, Any]) -> list[str]:
    f, q = int(float(p[rule.features])), int(float(p[rule.traits]))
    share = results.shared_feature_probability(f, q)
    out = [f"At the random start two neighbours can interact with probability {_fmt(share)}: the chance "
           f"that they share at least one of the {f} features (exact). The higher this is, the fewer "
           "regions tend to survive."]
    if (f, q) in AXELROD_TABLE_2:
        out.append(f"The source's Table 2, for a 10 x 10 grid with sides and four neighbours: "
                   f"{AXELROD_TABLE_2[f, q]:.1f} stable regions on average over ten runs with these "
                   "numbers of features and traits.")
    if q <= 2:
        out.append("With at most two traits per feature the stable regions of a connected network hold "
                   "at most two different cultures, each the complement of the other (the source's "
                   "footnote 13).")
    if q == 1:
        out.append("With one trait per feature all sites are identical from the start and nothing happens.")
    return out


def _board_hints(spec: ModelSpec, rule: RelocationRule, p: dict[str, Any]) -> list[str]:
    from .engines import engine_for

    engine: Any = engine_for(spec.engine, rule)
    rows, cols, first, second = engine._sizes(spec, p, rule)
    table = [int(x) for x in np.asarray(p[rule.min_like], np.float64).ravel()]
    out = [f"The board has {rows * cols} squares: {first} individuals of the first group, {second} of the "
           f"second and {rows * cols - first - second} vacant squares."]
    if table == [1, 1, 2, 2, 3, 3, 4, 4]:
        out.append("Everybody wants at least half of the neighbours to be of the own group. In the "
                   "source's experiments on a 13 x 16 board this ends with ratios of like to opposite "
                   "neighbours 'upwards of four to one'. Measured here over 200 random boards with "
                   "equal groups and 30% vacant squares: 3.6 to 1 on average (a share of 0.78), and 39% "
                   "of the individuals end with no neighbour of the other group.")
    elif table == [1, 1, 1, 1, 2, 2, 2, 2]:
        out.append("This is the source's demand of about one-third (Fig. 11). It reports ratios of like "
                   "to opposite neighbours below 1.5; measured here over 200 random boards with equal "
                   "groups and 30% vacant squares: 1.31 on average.")
    else:
        out.append("The source reports slight separation when the demand is for about one-third like "
                   "neighbours and striking separation when it is for one-half or more.")
    if rows * cols - first - second == 0:
        out.append("There is no vacant square, so nobody can move.")
    return out


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the sources' results say about the chosen parameters."""
    rule = spec.rule
    try:
        if isinstance(rule, FeatureCopyRule):
            return _culture_hints(rule, graph, p)
        if _counts(rule):
            return _contagion_hints(graph, p)
        if isinstance(rule, RelocationRule):
            return _board_hints(spec, rule, p)
    except (ValueError, TypeError, KeyError):
        return []  # refused by the parameter check; nothing to say
    return []
