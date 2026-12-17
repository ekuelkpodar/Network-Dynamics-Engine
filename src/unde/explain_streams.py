"""Explanations for two competing SIS contagions (PM-011).

:mod:`unde.explain` asks this module; each function returns ``None`` (or
nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from . import analytic_streams as closed
from .spec import CompartmentalRule, ModelSpec

#: above this number of nodes the largest eigenvalue is not computed for a hint
_HINT_NODES = 20000


def _competing(rule: Any) -> bool:
    return isinstance(rule, CompartmentalRule) and rule.states == ("S", "I1", "I2")


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not _competing(rule):
        return None
    b1, b2, m1, m2 = (_sym(spec, n) for n in ("beta1", "beta2", "mu1", "mu2"))
    return [
        "Every node is susceptible, or carries contagion 1, or carries contagion 2. It never "
        "carries both.",
        f"A susceptible node catches contagion 1 at rate {b1} for each neighbour that carries "
        f"contagion 1, and contagion 2 at rate {b2} for each neighbour that carries contagion 2 "
        "(times the link weight, on a weighted network). Whichever comes first takes the node; "
        "while it carries one contagion it cannot catch the other.",
        f"A node carrying contagion 1 recovers at rate {m1}, a node carrying contagion 2 at rate "
        f"{m2}, whatever its neighbours are doing. A recovered node is susceptible again, to both.",
        "All nodes follow the same rates: neither contagion is favoured anywhere on the network.",
        "Time is continuous. A rate r means the waiting time is random with mean 1/r "
        "(exponentially distributed), so events happen one at a time, in random order.",
        "The run starts with the chosen nodes carrying contagion 1 and contagion 2 in turn "
        "(first 1, second 2, third 1, ...) and all others susceptible. Choose at least two nodes, "
        "or only contagion 1 is present.",
        "The run ends when nobody carries a contagion or a limit is reached. A contagion that can "
        "persist on the network keeps the run going for a very long time: set a time limit.",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the parameters sit relative to the source's conditions."""
    if not _competing(spec.rule):
        return []
    b1, b2, m1, m2 = (float(p[k]) for k in ("beta1", "beta2", "mu1", "mu2"))
    out = ["The source's result (for its mean-field equations): the strength of a contagion is "
           "λβ/μ, with λ the largest eigenvalue of the network's adjacency matrix. If both "
           "strengths are below 1, both contagions die out. Otherwise the stronger one persists "
           "and the weaker one dies out completely, even if it could persist on its own. The "
           "proof is for a connected, undirected network."]
    if m1 <= 0 or m2 <= 0:
        out.append("With a recovery rate of 0 a contagion never loses a node; the source's "
                   "strengths are not defined.")
        return out
    if (getattr(graph, "kind", "none") != "static" or graph.directed
            or not 2 <= graph.n_nodes <= _HINT_NODES):
        return out
    s1, s2 = closed.competing_sis_strengths(graph, b1, b2, m1, m2)
    outcome = closed.competing_sis_outcome(s1, s2)
    text = f"On this network the strengths are {s1:.4g} for contagion 1 and {s2:.4g} for contagion 2. "
    if outcome == "none":
        text += "Both are below 1: both contagions are expected to die out."
    elif outcome == "undetermined":
        text += ("The source's result does not decide this case (equal strengths, or the larger "
                 "one exactly 1). With equal strengths neither contagion is driven out by the "
                 "other; which one disappears first is a matter of chance.")
    else:
        win, lose, weak = ("1", "2", s2) if outcome == "first" else ("2", "1", s1)
        text += f"Contagion {win} is expected to persist and contagion {lose} to die out"
        text += (", although it could persist on its own." if weak > 1 else ".")
        if min(s1, s2) > 0 and max(s1, s2) / min(s1, s2) < 1.2:
            text += (" The strengths are close: the weaker contagion disappears only after a "
                     "long time.")
    out.append(text)
    out.append("In a run every contagion dies out eventually by chance, and a contagion that "
               "starts on few nodes can be lost early even when it is the stronger one. The "
               "mean-field threshold is a lower bound: on sparse networks a contagion needs a "
               "strength somewhat above 1 to persist.")
    return out


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not this module's."""
    if not _competing(rule):
        return None
    return [
        "The number of nodes carrying each contagion over time. The weaker contagion can grow "
        "first and even lead for a while before it is driven out.",
        "The numbers at the end of the run (final I1, final I2): with unequal strengths at most "
        "one of them is far from zero once the run is long enough.",
        "The level of the surviving contagion: it is the level that contagion reaches on the "
        "same network without a competitor. On a complete network of N nodes it is about "
        "N − μ/β nodes.",
        "Peak I1: the largest number of nodes carrying contagion 1 at the same time, and when. "
        "'Nodes ever reached' counts the nodes that ever carried contagion 1.",
        "Across many runs, how often each contagion is the one that survives, and how long the "
        "other one lasts: the closer the strengths, the longer the contest.",
    ]
