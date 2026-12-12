"""Explanations for three structural models of engine E10: Cont–Bouchaud
herding (PM-193), limited path percolation (PM-277) and food-web co-extinction
(PM-162).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from . import analytic
from .spec import ClusterDemandRule, ExtinctionRule, ModelSpec, StructuralRule
from .substrates import metrics


def _sym(spec: ModelSpec, name: str | None) -> str:
    assert name is not None
    return spec.param(name).symbol or name


def _limited(rule: Any) -> bool:
    return isinstance(rule, StructuralRule) and rule.process == "limited-path"


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, ClusterDemandRule):
        n, c, o, lam = (_sym(spec, x) for x in (rule.agents, rule.coordination, rule.orders, rule.depth))
        return [
            f"There is no network to supply: the model has {n} traders and draws their links itself.",
            f"In each period every pair of traders is linked with probability {c} / {n}, so a trader "
            f"has {c} links on average. Traders joined by links, directly or through others, form a "
            "group.",
            "Every group decides as one, independently of the other groups and of its own size: all "
            f"its members buy one unit with probability {o} / (2{n}), all sell one unit with the "
            "same probability, and otherwise none of them trades.",
            "The excess demand of the period is the number of buyers minus the number of sellers. "
            f"The price moves by the excess demand divided by {lam}.",
            "The next period starts again with new links and new decisions. The run lasts for the "
            "number of periods you set.",
        ]
    if isinstance(rule, ExtinctionRule):
        return [
            "The network is a food web. An arrow points from a species to a species that eats it. "
            "A species that eats nothing in the web is basal (a plant, for example).",
            "Species are removed one at a time. The parameter 'order' says which one goes next: the "
            "species with the most links in the web that is left (links to what it eats and to what "
            "eats it both count), a random species, the species with the most links among those "
            "that are not basal, or the species with the fewest links. If several species have the "
            "same number of links, one of them is taken at random.",
            "After each removal, every species that is not basal and has nothing left to eat goes "
            "extinct too (a secondary extinction). That can take the food from further species, and "
            "so on, until every remaining species that needs food still has some.",
            "Basal species never go extinct in this way; they can only be removed.",
            "The run ends when no species is left, or, if basal species are protected, when only "
            "basal species are left.",
        ]
    if _limited(rule):
        p, a, m = (_sym(spec, x) for x in (rule.occupation, rule.stretch, rule.origins))
        return [
            f"Every link is kept with probability {p}, independently, and removed otherwise. All "
            "nodes stay.",
            "Two nodes count as connected only if a path of kept links still joins them and the "
            f"shortest such path is at most {a} times as long as the shortest path between them "
            "before the removal.",
            f"The run picks {m} nodes at random in the largest piece that is left (all of its nodes "
            "if it has fewer). For each it counts the nodes connected to it in this sense, itself "
            "included, and reports the average.",
            "In the picture, the colours refer to the first of these nodes: which nodes it still "
            "reaches within the length limit, which only by a path that is too long, and which are "
            "outside the largest piece.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, ClusterDemandRule):
        return [
            "The price, period by period, and the excess demand that moved it.",
            "The largest group of each period: when it happens to trade, the price jumps.",
            "Across many runs of one period each: the distribution of the excess demand. It has more "
            "large values than a bell curve of the same width, the more so the closer c is to 1 and "
            "the fewer traders are active.",
            "With c above 1 one group holds a sizeable share of all traders; when it trades, the "
            "move is a crash or a boom.",
        ]
    if isinstance(rule, ExtinctionRule):
        return [
            "The number of secondary extinctions as species are removed.",
            "Robustness: the share of species that had to be removed before the chosen share of all "
            "species (one half by default) was lost, removals and secondary extinctions together. "
            "It is at most that share; a small value means the web collapses after few removals.",
            "Compare the orders: removing the best-connected species first usually does far more "
            "damage than removing species at random.",
            "With 'random' and with ties, runs differ: use an ensemble for the average.",
        ]
    if _limited(rule):
        return [
            "The number of nodes reached within the length limit, as a fraction of all nodes, next "
            "to the size of the largest piece left by the removal.",
            "With a length factor of 1 only nodes whose distance has not grown at all are counted; "
            "with a very large factor every node of the same piece is.",
            "Repeat on larger networks: below a threshold share of kept links the fraction reached "
            "shrinks as the network grows, above it the fraction stays put.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the parameters sit relative to results of the sources."""
    rule: Any = spec.rule
    out: list[str] = []
    if isinstance(rule, ClusterDemandRule):
        c, orders = float(p[rule.coordination]), float(p[rule.orders])
        n = float(p[rule.agents])
        if c < 1.0 and orders > 0.0:
            m = analytic.herding_moments(c, orders)
            out.append(f"With c = {c:.3g} below 1 the groups stay small: a trader's group has "
                       f"{m['mean_cluster_of_an_agent']:.3g} members on average. For very many "
                       f"traders the excess demand of a period has variance {m['variance']:.4g} and "
                       f"excess kurtosis {m['excess_kurtosis']:.3g} (a bell curve has 0). With "
                       f"N = {n:.6g} traders the largest groups are cut off and the kurtosis is "
                       "smaller than that, clearly so when c is close to 1.")
        elif c >= 1.0:
            out.append(f"With c = {c:.3g} at or above 1 a single group holds a sizeable share of all "
                       "traders. The source's formulas for the variance and the kurtosis hold only "
                       "below 1.")
        return out
    if getattr(graph, "kind", "none") != "static":
        return out
    if isinstance(rule, ExtinctionRule) and graph.directed and graph.n_edges:
        s = graph.n_nodes
        connectance = graph.n_edges / (s * s)
        order = str(p[rule.order])
        text = (f"This web has {s} species and connectance (links / species²) {connectance:.3g}.")
        if order != "least-connected" and float(p[rule.level]) == 0.5:
            if 0.026 <= connectance <= 0.315:
                fit = analytic.food_web_robustness_fit(connectance, order)
                text += (" For the 16 real food webs of the source, a curve fitted to their "
                         f"robustness gives {min(fit, 0.5):.2f} at this connectance for this order "
                         "of removal. It describes those webs; a web built at random can differ.")
            else:
                text += (" The 16 real food webs of the source have connectance between 0.026 and "
                         "0.315; its fitted robustness curve says nothing outside that range.")
        out.append(text)
    if _limited(rule) and not graph.directed and graph.n_edges:
        k1, k2 = metrics.degree_moments(graph)
        branching = k2 / k1 - 1.0
        a, keep = float(p[rule.stretch]), float(p[rule.occupation])
        if branching > 1.0:
            need = analytic.limited_path_threshold(branching, a)
            side = "above" if keep > need else "below"
            what = ("a finite share of a very large network stays connected within the length limit"
                    if keep > need else
                    "the share connected within the length limit shrinks as the network grows")
            out.append(f"p = {keep:.3g} is {side} the threshold {need:.3g} for a = {a:.3g} "
                       "(estimate for very large random networks without short loops or degree "
                       f"correlations): {what}. Without a length limit the threshold would be "
                       f"{1.0 / branching:.3g}.")
    return out
