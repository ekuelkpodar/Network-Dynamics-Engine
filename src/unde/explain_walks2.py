"""Explanations for three walk models: extreme events of random walkers
(PM-204) and fractional diffusion (PM-033), both run by engine E3, and the
self-avoiding walk (PM-168), run by engine E1.

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic
from .spec import LinearRule, ModelSpec, SelfAvoidingWalkRule, WalkerLoadRule
from .substrates import metrics

#: above this size the hints skip anything that needs the full eigendecomposition
_HINT_NODES = 600


def _sym(spec: ModelSpec, name: str | None) -> str:
    return (spec.param(name).symbol or name) if name is not None else ""


def _is_fractional(rule: Any) -> bool:
    return isinstance(rule, LinearRule) and rule.reweight == "fractional-laplacian"


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, WalkerLoadRule):
        m = _sym(spec, rule.threshold)
        return [
            "Many walkers sit on the nodes of the network; a node can hold any number of them. "
            f"Their number is {_sym(spec, rule.walkers_per_link)} times the number of links.",
            "At every step every walker moves to one of the neighbours of its node, each neighbour "
            "being equally likely. The walkers take no notice of each other.",
            "The load of a node is the number of walkers on it. In the long run a walker is found "
            "on a node in proportion to the node's number of links, so a hub carries more load "
            "than a node with few links, and each node's load fluctuates around its own mean.",
            f"A node has an extreme event at a step when its load is more than {m} standard "
            "deviations above its own mean. The threshold is therefore different for every node: "
            "it measures an unusual load for that node, not a large load as such.",
            "With the 'stationary' start each walker is placed on a node drawn in proportion to "
            "its number of links, which is the long-run distribution; with the 'uniform' start "
            "all nodes are equally likely and the first steps are a transient.",
            "A run has no end of its own: it stops at the step limit.",
        ]
    if isinstance(rule, SelfAvoidingWalkRule):
        if rule.growth == "kinetic":
            return [
                "A single walker starts on one node. Every node it has been on is marked as visited.",
                "At every step the walker moves to one of the neighbours of its node that it has "
                "not visited, each of them being equally likely.",
                "When all neighbours of its node have been visited the walker is blocked and the "
                "walk ends. The number of steps made is the walk's length (its attrition length).",
            ]
        return [
            "A single walker starts on one node. Every node it has been on is marked as visited.",
            "At every step the walker picks one of the neighbours of its node other than the one "
            "it just came from, each of them being equally likely (at the first step, any "
            "neighbour).",
            "If the node picked has not been visited the walker moves there. If it has, the walk "
            "has run into itself and ends. The number of steps made is the walk's length (its "
            "self-intersection length).",
        ]
    if not _is_fractional(rule):
        return None
    assert isinstance(rule, LinearRule)
    g = _sym(spec, rule.reweight_param)
    out = [
        "The Laplacian matrix L of the network has each node's number of links on the diagonal "
        "and −1 for every link. Ordinary diffusion moves content along links at a rate given by L.",
        f"Here L is replaced by its power L^{g}, computed from the eigenvalues and eigenvectors of "
        f"L. For {g} below 1 this matrix has an entry for every pair of nodes, also for pairs "
        "that are not linked: content passes directly between distant nodes, the more weakly the "
        f"further apart they are. At {g} = 1 it is ordinary diffusion.",
    ]
    if rule.mode == "flow":
        out += [
            f"Every node holds a number. In continuous time each pair of nodes i, j exchanges "
            f"content at the rate −(L^{g})_ij times the difference of their values.",
            "The total over all nodes stays constant and the values approach the same value "
            "everywhere.",
            "There is no randomness: the same start always gives the same result. The solution is "
            "computed exactly at the requested times, not by small time steps. Set a time limit.",
        ]
    elif rule.mode == "walker":
        out += [
            f"A single walker sits on one node. At every step it jumps from its node i to another "
            f"node j with probability −(L^{g})_ij / (L^{g})_ii; it never stays where it is.",
            "On a long ring the probability of a jump over d links falls off as a power of d, "
            f"d^−(1 + 2{g}): mostly short moves, now and then a long one (a Lévy flight).",
            "The run records where the walker has been.",
        ]
    else:
        out += [
            f"Every node holds the probability that a walker is on it. At every iteration a node i "
            f"passes all of it on, the share −(L^{g})_ij / (L^{g})_ii going to node j.",
            "There is no randomness. The run ends when the values stop changing (to within "
            "numerical precision) or at the iteration limit. The total stays constant.",
        ]
    return out


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, WalkerLoadRule):
        return [
            "How many nodes have an extreme event at each step, and the largest excess load of any "
            "node in units of its own standard deviation.",
            "The total number of extreme events and their rate per node and step.",
            "Per node, in a single run: the number of extreme events, the mean and variance of its "
            "load, its threshold, and the mean number of steps between its events.",
            "Compare nodes by their number of links: with the default threshold the nodes with few "
            "links have extreme events more often than the hubs, although the hubs carry far more "
            "load.",
        ]
    if isinstance(rule, SelfAvoidingWalkRule):
        return [
            "The length of the walk: the number of steps before it ended.",
            "The number of visited nodes over time, and how far the walker is from its start node "
            "(links on the shortest path). On a large network the separation first grows by one "
            "per step and then levels off.",
            "Across many runs look at the distribution of lengths. The kinetic growth walk gets "
            "much further than the non-reversal walk, and both get further on larger networks.",
        ]
    if not _is_fractional(rule):
        return None
    assert isinstance(rule, LinearRule)
    if rule.mode == "walker":
        return ["Nodes visited at least once: with a smaller exponent the walker reaches new "
                "regions sooner instead of going back and forth.",
                "Where the walker ended.",
                "How often each node was visited: in the long run proportional to its fractional "
                "degree, the diagonal entry of the fractional Laplacian."]
    return ["Smallest, largest and spread (standard deviation) of the node values over time: the "
            "spread falls faster the smaller the exponent.",
            "The total over all nodes, which should stay constant."]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to known results (empty for other models)."""
    rule = spec.rule
    out: list[str] = []
    if getattr(graph, "kind", "none") != "static" or graph.directed or graph.n_nodes < 2:
        return out
    if isinstance(rule, WalkerLoadRule) and graph.n_edges > 0 and int(graph.out_degree.min()) > 0:
        from .engines.e3_walkers import n_walkers

        walkers = n_walkers(float(p[rule.walkers_per_link]), graph.n_edges)
        if walkers >= 1:
            m = float(p[rule.threshold])
            deg = graph.out_degree
            lo, hi = int(deg.min()), int(deg.max())
            f = analytic.extreme_event_probability(np.array([lo, hi]), graph.n_edges, walkers, m)
            out.append(f"{walkers} walkers. In the stationary state a node with {lo} links (the fewest "
                       f"here) has an extreme event at a given step with probability {f[0]:.3g}, a "
                       f"node with {hi} links (the most) with probability {f[1]:.3g}: exact binomial "
                       "tail probabilities (the source's Eq. 9), valid on a connected network.")
            rate = float(analytic.extreme_event_probability(deg, graph.n_edges, walkers, m).mean())
            out.append(f"Expected rate of extreme events per node and step: {rate:.3g}.")
    if isinstance(rule, SelfAvoidingWalkRule):
        k1, k2 = metrics.degree_moments(graph)
        if k1 > 0 and k2 > 2 * k1 and int(graph.out_degree.min()) >= 1:
            approx = ("an approximation for random networks without degree correlations and for "
                      "walks much shorter than the network")
            out.append(f"Kinetic growth walk: the source's formula gives a mean length of about "
                       f"{analytic.attrition_length_mean(graph):.3g} steps on this network "
                       f"(its Eq. 23; {approx}).")
            out.append(f"Non-reversal walk: the source's formula gives a mean length of about "
                       f"{analytic.self_intersection_length_mean(graph):.3g} steps (its Eq. 17; "
                       "the same approximation).")
    if _is_fractional(rule) and graph.weights is None and graph.n_nodes <= _HINT_NODES \
            and metrics.is_connected(graph):
        gamma = float(p["gamma"])
        if 0.0 < gamma <= 1.0:
            t_frac = analytic.fractional_global_time(graph, gamma)
            t_one = analytic.fractional_global_time(graph, 1.0)
            out.append(f"Global time of the walk (the source's Eq. 23; smaller means the network is "
                       f"explored faster): {t_frac:.3g} at γ = {gamma:g}, against {t_one:.3g} for the "
                       "ordinary random walk (γ = 1). Exact for this network.")
    return out
