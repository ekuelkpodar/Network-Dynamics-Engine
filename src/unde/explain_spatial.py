"""Explanations for the metapopulation reaction-diffusion process (PM-159) and
for lateral inhibition by Delta-Notch signalling (PM-311).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from . import analytic
from .spec import ModelSpec, OdeRule, ReactionDiffusionRule
from .substrates import metrics

#: the hints compute an eigenvalue of a dense matrix; not above this many nodes
_MOST_NODES_FOR_MODE = 1500


def _particles(rule: Any) -> bool:
    return isinstance(rule, ReactionDiffusionRule)


def _cells(rule: Any) -> bool:
    return isinstance(rule, OdeRule) and rule.system == "lateral-inhibition"


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if _particles(rule):
        passive, active = rule.states
        return [
            f"Particles of two kinds, {passive} and {active}, sit on the nodes of the network. A "
            "node can hold any number of them, or none. Read as an epidemic: nodes are places, "
            f"particles are people, {active} is infected and {passive} is susceptible.",
            "Time advances in steps, and every step has two parts: first the particles react "
            "inside their nodes, then they move.",
            f"Reaction, in all nodes at once. Every {active} particle turns into {passive} with "
            f"probability µ. Every {passive} particle in a node that holds b particles of kind "
            f"{active} turns into {active} with probability 1 − (1 − β)^b (type I: it can react "
            f"with each of them), or 1 − (1 − β/ρ_i)^b (type II: every particle has a limited "
            "number of contacts, so β is divided by the number ρ_i of particles in the node).",
            f"Movement. Every {active} particle hops to a neighbouring node, each neighbour being "
            f"equally likely. The {passive} particles do the same, or stay where they are, as "
            "the parameter a_moves says.",
            "The total number of particles never changes: it is the density ρ times the number "
            "of nodes. At the start every particle is put on a node drawn at random.",
            f"The run ends when no {active} particle is left, because none can then appear; "
            "otherwise it runs to the step limit.",
            "Every particle is followed individually; the work per step grows with the number "
            "of particles.",
        ]
    if _cells(rule):
        return [
            "Every node is a cell with two levels: its Notch activity n (how strongly it is being "
            "inhibited) and its Delta activity d (how strongly it inhibits its neighbours).",
            "Notch follows the Delta of the neighbours: dn/dt = f(mean of d over the cell's "
            "neighbours) − n, with f(x) = x^k / (a + x^k), which rises from 0 to 1.",
            "Delta follows the cell's own Notch, the other way round: dd/dt = v (g(n) − d), with "
            "g(x) = 1 / (1 + b x^h), which falls from 1 towards 0.",
            "Together this is a feedback between neighbours: a cell with a little more Delta "
            "raises Notch in its neighbours, which lowers their Delta, which lowers its own "
            "Notch, which raises its Delta further. If the feedback is strong enough, small "
            "differences grow into a pattern of cells with low Notch and high Delta (the "
            "'primary fate') surrounded by cells with high Notch and low Delta.",
            "The mean over neighbours is the summed Delta of the neighbours divided by the "
            "number of contacts of the cell: its number of neighbours, or the fixed number given "
            "as contacts. With a fixed number, a cell with fewer neighbours borders on cells "
            "without Delta (the edge of a tissue).",
            "The equations have no end of their own: a run needs a time limit, and they are "
            "integrated numerically to high accuracy up to it. Time is counted in mean lifetimes "
            "of Notch activity; with the default values a pattern has formed by time 30 to 60.",
            "The equations are deterministic. Runs differ only in the starting levels, drawn at "
            "random from a narrow range unless explicit values are given. Cells that start "
            "exactly alike stay alike.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not this module's."""
    if _particles(rule):
        passive, active = rule.states
        return [
            f"{passive} particles per node and {active} particles per node: the two densities, "
            "which add up to ρ at all times.",
            f"share of particles that are {active}: ρ_B/ρ, the quantity the source plots. It "
            "settles on a positive level (active state) or falls to zero (absorbing state).",
            "late_mean_active_share (in the summary): that share averaged over the second half "
            "of the run; extinct is 1 when the run ended without any " + active + " particle.",
            f"The numbers of {passive} and {active} particles on every node at the end are "
            "stored with a single run: plotted against the degree they show which kind piles "
            "up on the hubs.",
        ]
    if _cells(rule):
        return [
            "mean_notch and mean_delta: the levels averaged over all cells. They first move "
            "towards the levels of the state in which all cells are alike.",
            "notch_range: highest minus lowest Notch level. Near zero while the cells are alike; "
            "it grows when a pattern forms and is close to 1 in a full pattern.",
            "low_notch_cells: the number of cells whose Notch level is below that of the state in "
            "which all cells are alike (homogeneous_notch in the summary). In a pattern these "
            "are the cells that deliver inhibition. The dividing line is this library's choice; "
            "the source gives none.",
            "adjacent_low_notch_pairs: links that join two low-Notch cells. The source never saw "
            "such neighbours on a line of cells.",
            "late_change (in the summary): how much the first three quantities still changed "
            "over the last tenth of the run; close to zero when the pattern has settled. The "
            "final levels of every cell are stored with a single run.",
        ]
    return None


def _particle_hints(graph: Any, p: dict[str, Any]) -> list[str]:
    mu, beta, rho = float(p["mu"]), float(p["beta"]), float(p["density"])
    if beta <= 0:
        return ["β = 0: no A particle can become B, and B dies out."]
    if p["reaction"] == "type-II":
        side = "above" if beta > mu else "not above"
        return [f"Type II reaction: β/µ = {beta / mu if mu > 0 else float('inf'):.3g} is {side} 1, "
                "the source's mean-field threshold, which does not depend on the density or on "
                "the network. In the simulation the threshold is close to 1 at 20 or more "
                "particles per node and higher at low densities (between 1.2 and 1.5 at 5 "
                "particles per node, measured here).",
                f"Mean-field share of B: {analytic.metapopulation_mean_field_active_share(mu, beta):.3g}; "
                "the simulated share is lower."]
    out = []
    if p["a_moves"] == "no":
        rho_c = analytic.metapopulation_critical_density(mu, beta)
        out.append(f"Type I reaction with A at rest: the density ρ = {rho:.3g} is "
                   f"{'above' if rho > rho_c else 'not above'} the threshold µ/β = {rho_c:.3g}, "
                   "which is the same on every network (the source's mean-field result; in "
                   "simulations activity starts slightly above it).")
        if rho > rho_c:
            share = analytic.metapopulation_mean_field_active_share(mu, beta, rho)
            out.append(f"Mean-field share of B: {share:.3g}; the simulated share is lower.")
        return out
    if getattr(graph, "kind", "none") != "static" or graph.n_nodes == 0 or graph.n_edges == 0:
        return out
    k1, k2 = metrics.degree_moments(graph)
    rho_c = analytic.metapopulation_critical_density(mu, beta, k1, k2)
    out.append(f"Type I reaction with A moving: the density ρ = {rho:.3g} is "
               f"{'above' if rho > rho_c else 'not above'} the threshold "
               f"(<k>²/<k²>) µ/β = {rho_c:.3g} of this network (the source's Eq. 6, a mean-field "
               f"result for networks without degree correlations). With A at rest it would be "
               f"µ/β = {mu / beta:.3g}: the more unequal the degrees, the lower the threshold.")
    return out


def _cell_hints(graph: Any, p: dict[str, Any]) -> list[str]:
    a, b, k, h, v = (float(p[name]) for name in ("a", "b", "k", "h", "v"))
    if not (a > 0 and b > 0 and v > 0):
        return []
    n0, d0 = analytic.lateral_inhibition_homogeneous_state(a, b, k, h)
    fb = analytic.lateral_inhibition_feedback(a, b, k, h)
    out = [f"If all cells are alike they settle at Notch {n0:.3g} and Delta {d0:.3g}. The feedback "
           f"there is f'g' = {fb:.3g}. The source's conditions for a pattern to grow out of small "
           "differences: below −1 on a line of cells (its Eq. 3), below −2 on an array of "
           "hexagonal cells."]
    if (getattr(graph, "kind", "none") != "static" or graph.n_nodes > _MOST_NODES_FOR_MODE
            or graph.n_edges == 0):
        return out
    try:
        q = analytic.lateral_inhibition_network_mode(graph, int(float(p["contacts"])))
    except ValueError:
        return out
    grows = q * fb > 1.0
    text = (f"On this network the averaging over neighbours has the smallest eigenvalue {q:.3g}, "
            f"so the cells-alike state is {'unstable' if grows else 'stable'} (unstable when "
            f"that number times f'g' exceeds 1; here {q * fb:.3g}). This is the source's "
            "Appendix B applied to a general network (own derivation)")
    if float(p["contacts"]) != 0:
        text += "; with a fixed number of contacts and cells at an edge it is a guide only"
    if grows:
        rate = analytic.lateral_inhibition_growth_rate(a, b, k, h, v, q)
        text += (f". Small differences grow by a factor e every {1.0 / rate:.3g} time units, after "
                 "the levels have come close to the cells-alike state")
    else:
        text += ". Expect all cells to end alike"
    out.append(text + ".")
    return out


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to the source's thresholds."""
    try:
        if _particles(spec.rule):
            return _particle_hints(graph, p)
        if _cells(spec.rule):
            return _cell_hints(graph, p)
    except (ValueError, TypeError, KeyError):
        return []
    return []
