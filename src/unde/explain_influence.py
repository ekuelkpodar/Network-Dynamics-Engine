"""Explanations for the general threshold model (PM-017) and the triggering
model (PM-018).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .spec import ModelSpec, SetActivationRule

_VALUES = ("Every link u → v carries a value between 0 and 1. With 'inverse-in-degree' all links "
           "into a node have the same value and add up to 1; with 'uniform' every link has the "
           "value p; with 'edge-weights' the value is the link's weight. An undirected link "
           "counts in both directions.")
_END = ("The run goes round by round: the nodes that switched on in one round act on their "
        "neighbours in the next. It ends by itself with the first round in which nobody "
        "switches on; no time limit is needed.")


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, SetActivationRule):
        return None
    if rule.form == "threshold-function":
        return [
            "Every node is inactive or active, and an active node stays active. The initial "
            "nodes are active from the start.",
            "Before the run every node draws a threshold, a number between 0 and 1, uniformly "
            "at random, and keeps it. A low threshold means the node is easily persuaded.",
            _VALUES,
            "Each node has a function f of the set of its active in-neighbours. It is 0 when "
            "none is active and never falls when more become active. The node switches on in "
            "the round after f has reached its threshold.",
            "The function is chosen for the whole network. Linear: the sum of the values of "
            "the links from active neighbours (the Linear Threshold Model; the values into a "
            "node must add up to at most 1). Independent: 1 − the product of (1 − value) over "
            "those links, which is the chance that at least one of independent attempts "
            "succeeds (the Independent Cascade Model).",
            "Any-neighbour: the node's level p_v as soon as one neighbour is active, and no "
            "more after that, so only the first active neighbour matters. All-neighbours: 0 "
            "until every in-neighbour is active, then 1, so the node waits for all of them "
            "whatever its threshold. By-count: the entry of the table 'levels' for the number "
            "of active neighbours; for example (0, 0, 1) means that two active neighbours are "
            "needed and are enough.",
            "The same process can be told as a cascade: when one more neighbour u becomes "
            "active and the set S of earlier ones has failed, u succeeds with probability "
            "(f(S with u) − f(S)) / (1 − f(S)).",
            _END,
        ]
    return [
        "Every node is inactive or active, and an active node stays active. The initial nodes "
        "are active from the start.",
        "Before the run every node draws its triggering set: a random set of its in-neighbours, "
        "drawn independently of all other nodes and kept for the whole run. A link from a "
        "member of the set is called live; the other links are blocked.",
        _VALUES,
        "A node switches on in the round after any member of its triggering set is active. So "
        "the nodes active at the end are exactly those that can be reached from the initial "
        "nodes over live links.",
        "How the set is drawn is chosen for the whole network. Independent: every in-neighbour "
        "joins with the value of its link, independently of the others (the Independent "
        "Cascade Model). At-most-one: a single in-neighbour is picked with the value of its "
        "link, and nobody with the remaining probability (the Linear Threshold Model; the "
        "values into a node must add up to at most 1).",
        "All-or-none: with the node's level p_v the set is all in-neighbours, otherwise it is "
        "empty. The node then follows the first neighbour that becomes active with "
        "probability p_v and ignores everybody after that (the Only-Listen-Once Model).",
        _END,
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, SetActivationRule):
        return None
    return [
        "active: the number of active nodes, which only grows; inactive: the rest; newly "
        "active: the nodes that switched on in the newest round (the run ends when it is 0).",
        "In the summary: the cascade size (all active nodes, the initial ones included), its "
        "share of the network, the number of initial nodes and the last round in which a node "
        "switched on. A single run also stores every node's round of activation (empty if it "
        "stayed inactive).",
        "Across many runs: the mean cascade size is the influence σ(A) of the initial set A, "
        "the quantity the source maximises over initial sets of a given size.",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to the source's results."""
    rule = spec.rule
    if not isinstance(rule, SetActivationRule):
        return []
    if getattr(graph, "kind", "none") != "static":
        return []
    try:
        return _hints(rule, graph, p)
    except (ValueError, TypeError, KeyError):
        return []


def _hints(rule: SetActivationRule, graph: Any, p: dict[str, Any]) -> list[str]:
    from .engines.e2_sets import link_values, per_node_level

    n = int(graph.n_nodes)
    function = str(p[rule.function])
    targets = np.asarray(graph.indices, np.int64)
    if targets.size == 0:
        return ["The network has no links: only the initial nodes are ever active."]
    in_degree = np.bincount(targets, minlength=n)
    out = []
    isolated = int(np.count_nonzero(in_degree == 0))
    if isolated:
        out.append(f"{isolated} of the {n} nodes have no incoming link and can be active only as "
                   "initial nodes.")
    uses_values = function in ("linear", "independent", "at-most-one")
    if uses_values:
        values = link_values(graph, str(p[rule.weights]), float(p[rule.probability]))
        total = np.bincount(targets, weights=values, minlength=n)
        top = float(total.max())
        text = (f"Link values from {float(values.min()):.4g} to {float(values.max()):.4g}; the "
                f"values into one node add up to at most {top:.4g}.")
        if function in ("linear", "at-most-one"):
            text += (" This rule needs every such sum to be at most 1"
                     + (": the run will be refused." if top > 1.0 + 1e-9 else ", which holds.")
                     + " A node whose sum is s stays inactive with probability 1 − s even when "
                       "all its neighbours are active.")
        out.append(text)
        mean = float(values.sum()) / n
        if rule.form == "triggering-set":
            out.append(f"A triggering set has {mean:.4g} members on average. The source notes "
                       "that with values 1/in-degree this average is 1 for the independent and "
                       "the at-most-one rule alike, which is why the two behave similarly "
                       "(its Sec. 3).")
        else:
            out.append(f"The link values into a node add up to {mean:.4g} on average. With "
                       "values 1/in-degree this is 1 for every node that has a neighbour: under "
                       "the linear function such a node is certain to switch on once all its "
                       "neighbours are active.")
    elif function in ("any-neighbour", "all-or-none"):
        level = per_node_level(p[rule.level], n, rule.level)
        out.append(f"Each node follows its first active neighbour with its level p_v (mean "
                   f"{float(level.mean()):.4g}) and never reconsiders. With p_v = 1 every node "
                   "that can be reached from the initial nodes ends up active.")
    elif function == "all-neighbours":
        single = int(np.count_nonzero(in_degree == 1))
        out.append(f"A node switches on only when all its in-neighbours are active; {single} of "
                   f"the {n} nodes have exactly one and follow it at once. Nothing is random "
                   "after the initial nodes are chosen. The influence of a set of initial nodes "
                   "is then not submodular: two nodes together can achieve more than the sum of "
                   "what each achieves alone (the source's Theorem 4.1).")
    else:
        assert rule.levels is not None
        levels = np.asarray(p[rule.levels], np.float64).ravel()
        need = int(np.argmax(levels > 0.0)) if np.any(levels > 0.0) else -1
        if need < 0:
            out.append("Every entry of the table is 0: no node ever switches on.")
        else:
            cannot = int(np.count_nonzero((in_degree < need) & (in_degree > 0)))
            out.append(f"The table is {', '.join(f'{x:.4g}' for x in levels)}: a node needs at "
                       f"least {need} active neighbour{'s' if need != 1 else ''} before it can "
                       f"switch on, and switches on for certain "
                       + (f"with {int(np.argmax(levels >= 1.0))}"
                          if np.any(levels >= 1.0) else "with no number of them")
                       + f". {cannot} of the {n} nodes have fewer in-neighbours than that and "
                         "can never switch on.")
    return out
