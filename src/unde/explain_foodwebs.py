"""Explanations for the random community of May (PM-161).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from . import analytic_foodwebs as formulas
from .spec import ModelSpec, OdeRule

_SYSTEM = "random-community"


def _mine(rule: Any) -> bool:
    return isinstance(rule, OdeRule) and rule.system == _SYSTEM


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not _mine(rule):
        return None
    return [
        "Every node is a species. The community is assumed to sit at an equilibrium of its "
        "populations; the model follows one number per species, x: how far its population is "
        "from that equilibrium (the disturbance). It may be positive or negative.",
        "A species alone returns to its equilibrium: its disturbance shrinks at the rate 1. This "
        "sets the unit of time.",
        "A link from species k to species j means that k affects j: the disturbance of j changes "
        "at the rate b_jk times the disturbance of k. A link of an undirected network counts in "
        "both directions.",
        "The strength b_jk of every link is drawn at random when a run starts and then stays "
        "fixed. It is as likely to be positive as negative, and its root mean square is α. The "
        "two strengths of a pair of species are drawn separately, so the pair can be predator and "
        "prey, competitors or mutualists.",
        "Written out: dx_j/dt = −x_j + Σ_k b_jk x_k. These are the source's equations: a linear "
        "model of small disturbances, with no growth rates and no Lotka–Volterra terms.",
        "If the community is stable all disturbances die away; if it is unstable they grow "
        "without bound. For a large community the source's result is: stable when α·√(n·C) is "
        "below 1 and unstable when it is above, where n is the number of species and C the "
        "connectance, the share of the n·(n−1) possible effects that are present.",
        "A run has no natural end and needs a time limit, in units of the time a species alone "
        "takes to return to equilibrium. An unstable run ends early, with the reason size-limit, "
        "when the disturbances have grown to 1,000,000,000,000.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not this module's."""
    if not _mine(rule):
        return None
    return [
        "length: the size of the whole disturbance, the square root of the sum of the squares of "
        "all x. It falls towards zero in a stable community and grows without bound in an "
        "unstable one. It may rise for a while before it falls.",
        "log_length: the natural logarithm of length. After a while it follows a straight line "
        "whose slope is the leading eigenvalue (it wiggles around the line when that eigenvalue "
        "comes with an oscillation).",
        "late_growth_rate (in the summary): the slope of log_length over the second half of the "
        "run. Negative: stable; positive: unstable.",
        "leading_eigenvalue (in the summary, up to 400 species): the largest real part of the "
        "eigenvalues of the drawn matrix; stable is 1 when it is negative. Compare it with "
        "late_growth_rate.",
        "complexity (in the summary): α·√(n·C) with the connectance C of this network. The "
        "source's result for large communities: stable below 1, unstable above.",
        "A single run also stores the final disturbance of every species, how many species affect "
        "it and how many it affects, and the list of the drawn strengths.",
    ]


def blocking(spec: ModelSpec, rule: Any, graph: Any, p: dict[str, Any],
             max_time: float | None) -> list[str]:
    """Reasons why a run on this network would be refused."""
    if not _mine(rule) or getattr(graph, "kind", "") != "static":
        return []
    from .engines.e4_foodwebs import MAX_INTERACTIONS, MAX_SPECIES, interaction_pattern
    if not 2 <= graph.n_nodes <= MAX_SPECIES:
        return [f"The network must have between 2 and {MAX_SPECIES} nodes (one species per node)."]
    if graph.weights is not None:
        return ["Link weights are not used (the strength of every link is drawn at random); give a "
                "network without weights."]
    pattern = interaction_pattern(graph)
    if pattern.nnz > MAX_INTERACTIONS:
        return [f"At most {MAX_INTERACTIONS} interactions (links, an undirected one counting twice); "
                f"this network has {pattern.nnz}."]
    if pattern.diagonal().any():
        return ["A link from a node to itself is not allowed (the effect of a species on itself is "
                "fixed at -1)."]
    return []


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the source's formulas say about the chosen parameters."""
    if not _mine(spec.rule):
        return []
    out: list[str] = []
    try:
        alpha = float(p["strength"])
        if graph is not None and getattr(graph, "kind", "") == "static" and graph.n_nodes >= 2:
            from .engines.e4_foodwebs import interaction_pattern
            n = int(graph.n_nodes)
            links = int(interaction_pattern(graph).nnz)
            connectance = links / (n * (n - 1))
            out.append(f"The network has {n} species and {links} effects of one species on another: "
                       f"connectance C = {connectance:.4g}.")
            if links > 0 and alpha >= 0:
                critical = formulas.may_critical_strength(n, connectance)
                value = formulas.may_complexity(alpha, n, connectance)
                side = ("below 1: a large community is almost certainly stable" if value < 1 else
                        "above 1: a large community is almost certainly unstable" if value > 1 else
                        "exactly 1: the edge of stability")
                out.append(f"α·√(n·C) = {value:.4g}, {side} (the source's Eqs. 5 and 6). The "
                           f"critical strength for this network is α = {critical:.4g}.")
                out.append("The result is for large communities. For a small one the change from "
                           "stable to unstable is spread over a range of strengths, and single "
                           "draws differ.")
                if not graph.directed:
                    out.append("This network is undirected: every pair of linked species affects "
                               "each other, with two separately drawn strengths. The source's "
                               "ensemble draws every single effect separately (the directed "
                               "random network).")
            elif links == 0:
                out.append("The network has no links: every disturbance decays at the rate 1.")
    except (ValueError, TypeError, KeyError, ZeroDivisionError):
        return []
    out.append("The run needs a time limit, in units of the time a species alone takes to return "
               "to equilibrium; 20 to 50 is enough to see whether the disturbance grows.")
    return out
