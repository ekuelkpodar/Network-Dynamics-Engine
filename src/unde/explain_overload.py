"""Explanations for explosive percolation (PM-124), overload breakdown in a
growing network (PM-189) and congestion-aware routing (PM-156).

:mod:`unde.explain` asks this module; each function returns ``None`` (or
nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from . import analytic
from .spec import EdgeChoiceRule, GrowthOverloadRule, ModelSpec, PacketRoutingRule

#: above this number of nodes the congestion threshold is not computed for a hint
_HINT_NODES = 2000


def _sym(spec: ModelSpec, name: str | None) -> str:
    assert name is not None
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, EdgeChoiceRule):
        n = _sym(spec, rule.nodes)
        return [
            f"There is no network to supply: the model starts with {n} nodes and no links, and "
            "adds links one at a time.",
            f"For every link, {rule.candidates} candidate links are drawn. Each candidate joins two "
            "different nodes picked at random, every pair being equally likely.",
            "One candidate is added and the others are thrown away. Which one depends on the "
            "clusters at its ends (a cluster is a set of nodes joined by links, directly or "
            "through others). The product rule adds the candidate for which the sizes of the two "
            "clusters, multiplied together, are smaller; the sum rule adds them up instead. The "
            "Bohman-Frieze rule adds the first candidate if it joins two single nodes and the "
            "second otherwise. 'random' always adds the first candidate, which is the same as "
            "adding links at random. The 'max' rules prefer the larger product or sum.",
            "If the candidates are equal under the rule, the first one drawn is added. A candidate "
            "whose two ends are already in the same cluster counts with that cluster's size twice; "
            "adding it changes no cluster.",
            "The run ends when all nodes are in one cluster, or after the number of links per "
            "node you set as the time limit.",
        ]
    if isinstance(rule, GrowthOverloadRule):
        m0, m = _sym(spec, rule.initial_nodes), _sym(spec, rule.links_per_node)
        fixed, per = _sym(spec, rule.max_load), _sym(spec, rule.max_load_per_node)
        return [
            f"There is no network to supply: the model grows one. It starts with {m0} nodes and no "
            "links. Time is counted in links added: one link per time step.",
            f"Every {m} steps a new node arrives. In each step the newest node adds one link to a "
            "node it is not yet linked to. With preferential attachment a node is chosen with "
            "probability proportional to its number of links plus one; with random attachment "
            "all nodes are equally likely.",
            "After every new link the load of each node is computed. The load of a node is its "
            "betweenness: for every ordered pair of other nodes that are connected, the share of "
            "their shortest paths that pass through the node, added up.",
            f"A node breaks when its load exceeds the limit {fixed} + {per} x N, where N = {m0} + "
            f"t / {m} is the number of nodes at time t. A node that breaks loses all its links but "
            "stays in the network, and new nodes can link to it again.",
            "All nodes above the limit break together. Then the loads are computed again on what "
            "is left, and nodes that are now above the limit break too, until none is. One link can "
            "in this way set off an avalanche.",
            "The growth has no end of its own: the run lasts for the number of links you set as "
            "the time limit.",
        ]
    if isinstance(rule, PacketRoutingRule):
        p, h = _sym(spec, rule.rate), _sym(spec, rule.awareness)
        return [
            f"The network starts empty. At every time step {p} packets are created. Each appears at "
            "a node chosen at random and is addressed to another node chosen at random.",
            "A node keeps the packets it holds in a queue and sends one per time step, the one "
            "that has waited longest.",
            f"The packet goes to the neighbour for which {h} x (hops from that neighbour to the "
            f"destination) + (1 - {h}) x (packets waiting at that neighbour) is smallest. With "
            f"{h} = 1 this is the neighbour closest to the destination; with smaller {h} a short "
            "queue can outweigh a longer way. If several neighbours are equally good, one of them "
            "is picked at random.",
            "All nodes choose at the same moment, looking at the queues as they are after the new "
            "packets of the step have been created, and all packets move together.",
            "A packet that reaches its destination leaves the network. The others join the end of "
            "the queue of the node they reach.",
            "The run lasts for the number of time steps you set as the time limit.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, EdgeChoiceRule):
        g, a = _sym(spec, rule.lower_exponent), _sym(spec, rule.upper_share)
        return [
            "The share of nodes in the largest cluster against the number of links added per "
            "node. With random links it rises smoothly from one half link per node; with the "
            "product rule it stays near zero much longer and then jumps.",
            f"t0, the last number of links at which the largest cluster is still below n to the "
            f"power {g}, and t1, the first at which it is above {a} n. Their difference (the "
            "window) says how suddenly the large cluster appears.",
            "Repeat with more nodes: for random links the window grows in proportion to the "
            "number of nodes, for the product rule it grows more slowly.",
            "t0 and t1 differ from run to run by more than the window, so the jump is seen in "
            "single runs and in the window, not in a curve averaged over runs.",
        ]
    if isinstance(rule, GrowthOverloadRule):
        return [
            "The largest connected component, the number of links and the mean inverse distance "
            "(the average of 1 / distance over all ordered pairs of nodes, 0 for pairs that are not "
            "connected), step by step.",
            "At first the network grows undisturbed. Then single nodes break and the network "
            "recovers; later a series of avalanches breaks it into small pieces, and it stays in "
            "pieces.",
            "The time of the first breakdown, the largest component the network ever reached and "
            "when, and the number of nodes that broke.",
            "With random attachment the network grows larger before it breaks, and then breaks "
            "without the phase of recovered breakdowns.",
            "With a limit that grows with the network, some runs build a large component and some "
            "never do: use an ensemble to see how often.",
        ]
    if isinstance(rule, PacketRoutingRule):
        return [
            "The number of packets in the network. Below a critical creation rate it settles; "
            "above it, it grows without end.",
            "The order parameter: the growth of that number per time step over the second half of "
            "the run, divided by the creation rate. It is 0 when packets leave as fast as they "
            "are created and 1 when none arrives.",
            "The longest queue. With routing by distance alone the packets pile up at a few "
            "central nodes; with traffic awareness the queues are spread over many nodes.",
            "Repeat with other creation rates: by distance alone congestion starts early and "
            "grows gradually; with traffic awareness it starts later and then sets in abruptly, "
            "after a time that can be long. Use long runs near the critical rate.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the parameters sit relative to results of the sources."""
    rule: Any = spec.rule
    out: list[str] = []
    if isinstance(rule, EdgeChoiceRule):
        n = float(p[rule.nodes])
        selection = str(p[rule.selection])
        standard = float(p[rule.lower_exponent]) == 0.5 and float(p[rule.upper_share]) == 0.5
        reported = analytic.explosive_percolation_reported()
        if selection == "product":
            text = (f"For the product rule the source reports that the large cluster appears at "
                    f"{reported['threshold']} links per node (from simulations of large networks).")
            if standard:
                text += (f" With these two levels it finds a window below 2 n^(2/3), which is "
                         f"{2.0 * n ** (2.0 / 3.0):.6g} links for n = {n:.6g}.")
            out.append(text)
        elif selection == "random":
            text = ("With random links a large cluster appears at 0.5 links per node and holds half "
                    "of the nodes at 0.693 "
                    "links per node (very large networks).")
            if standard:
                text += f" The window is then at least 0.193 n, {0.193 * n:.6g} links for n = {n:.6g}."
            out.append(text)
        else:
            out.append("The source gives numbers for the product rule and for random links only. It "
                       "says the sum rule behaves like the product rule, that the 'max' "
                       "rules give a gradual transition, and that rules like Bohman-Frieze are "
                       "expected to.")
    if isinstance(rule, GrowthOverloadRule):
        m = float(p[rule.links_per_node])
        fixed, per = float(p[rule.max_load]), float(p[rule.max_load_per_node])
        star = m * (m - 1.0)
        if per == 0.0:
            out.append(f"A new node that has linked to m = {m:.6g} otherwise unlinked nodes carries a "
                       f"load of m (m - 1) = {star:.6g}. "
                       + (f"The limit {fixed:.6g} is below that, so such a node breaks before it has "
                          "added all its links and no large network can form."
                          if fixed < star else
                          f"The limit {fixed:.6g} is above that, so a network can form at first."))
        out.append("In a connected network the largest load is at least (N - 1) x (mean distance - 1) "
                   "(Eq. 9 of the source), which grows faster than the number of nodes N. A limit "
                   "that is fixed, or grows only in proportion to N, is therefore exceeded sooner or "
                   "later, and the network breaks up.")
    if isinstance(rule, PacketRoutingRule) and getattr(graph, "kind", "none") == "static":
        rate, h = float(p[rule.rate]), float(p[rule.awareness])
        if graph.directed or graph.n_nodes < 2:
            return out
        if graph.n_nodes <= _HINT_NODES:
            try:
                threshold = analytic.routing_distance_only_threshold(graph)
            except ValueError:
                return out
            side = "above" if rate > threshold else "at or below"
            text = (f"Routing by distance alone (h = 1) congests this network above p = "
                    f"{threshold:.3g} packets per step: the busiest node then has to send more than "
                    f"one packet per step. p = {rate:.6g} is {side} that.")
        else:
            text = ("Routing by distance alone (h = 1) congests a network as soon as its busiest "
                    "node has to send more than one packet per step.")
        if h < 1.0:
            text += (" With h below 1 packets avoid busy nodes and congestion starts at a higher "
                     "rate (on the source's network at about 9 packets per step instead of 3), but "
                     "then sets in abruptly.")
        out.append(text)
    return out
