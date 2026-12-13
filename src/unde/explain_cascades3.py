"""Explanations for the influence graph of cascading outages (PM-129) and for
the infection with random transmission delays (PM-016).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .spec import InfluenceGraphRule, ModelSpec, TransmissionDelayRule

#: largest network for which the hints compute the expected cascade size (a dense n x n solve)
MATRIX_HINT_NODES = 1500


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if isinstance(rule, InfluenceGraphRule):
        if rule.trial == "one-component":
            trial = ("Each trial picks exactly one of the components that i influences, j with "
                     "probability g[j|i]. The same component can be picked more than once, so "
                     "the number of different components marked is k or a little less.")
        else:
            trial = ("Each trial tests every component that i influences separately: j is marked "
                     "with probability g[j|i], independently of the others. A trial marks one "
                     "component on average, but it can mark none or several, so the number of "
                     "components marked varies more than k does. This is the other way of "
                     "reading the source's description of a trial.")
        return [
            "The nodes are the components of a system that can go out of service (in the source, "
            "the transmission lines and transformers of a power grid). The network is not the "
            "physical grid: a link from i to j means that an outage of i can be followed by an "
            "outage of j, wherever j is.",
            "Every link carries the influence g[j|i]: given that the outage of i is followed by "
            "one outage, the probability that it is j. It is the link's weight divided by the "
            "total weight of the links out of i (all links out of i count equally without "
            "weights), so the influences of one component add up to 1.",
            "The run proceeds in generations. Generation 0 is the set of initial outages (the "
            "initial nodes).",
            "Every component i that went out in the last generation draws a whole number k from "
            "a Poisson distribution. Its mean is the propagation rate of i: λ₀ for an initial "
            "outage, λ₁₊ for a later one. Then i makes k trials.",
            trial,
            "The marked components that are still in service go out and form the next "
            "generation. A component goes out only once; it is not repaired during the run.",
            "The run ends by itself with the first generation in which nothing new goes out; no "
            "time limit is needed.",
            "In the source the rates and the influences are estimated from many cascades produced "
            "by a detailed power-system simulator; the estimate is available in Python "
            "(unde.engines.e6_influence.estimate_influence_graph) and its counters can be used "
            "as link weights.",
        ]
    if isinstance(rule, TransmissionDelayRule):
        return [
            "Every node is either not infected or infected, and an infected node stays infected. "
            "The initial nodes are infected at time 0.",
            "Every link has a transmission rate α. With 'uniform-draw' the rates are drawn once "
            "for the network, uniformly between α min and α max, each direction of a link "
            "separately, and stay the same in every run; with 'edge-weights' the link weights "
            "are the rates. A rate of 0 means that the link never transmits.",
            "When a node becomes infected, a delay is drawn for each of its links to a node that "
            "is not yet infected: after that delay the infection would arrive there. The delays "
            "of different links are independent.",
            "The shape of the delay is chosen for the whole network. Exponential: short delays "
            "are the most likely, mean 1/α. Power-law: no delay shorter than δ and a long tail, "
            "so that some links take very long. Rayleigh: delays cluster around a typical value "
            "(mean about 1.25/√α); very short and very long ones are both rare.",
            "A node is infected at the earliest arrival over all its infected neighbours: the "
            "first one to reach it wins, and later arrivals change nothing.",
            "Time is continuous and the run goes from one infection to the next (one step is one "
            "infection). It ends by itself when no further arrival is scheduled; no time limit "
            "is needed.",
            "A time limit (max_time) ends the run earlier: it is the source's observation window "
            "T, after which infections are not recorded (the source uses T = 10). With the "
            "power-law model and small rates some delays are astronomically long, so set a time "
            "limit to see what happens within a given window.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not this module's."""
    if isinstance(rule, InfluenceGraphRule):
        return [
            "outages in this generation: the number of components that went out in the newest "
            "generation; the run ends when it is 0.",
            "outages so far: the number of components out, the initial ones included.",
            "In the summary: the cascade size (all outages, as the source counts it), the "
            "initial and the dependent outages, the index of the last generation with an outage "
            "and the share of the components that are out. A single run also stores the "
            "generation in which every component went out (−1 if it stayed in service).",
            "Across many runs: the distribution of cascade sizes. Most cascades stop at once; "
            "with propagation rates near 1 a few become very large.",
        ]
    if isinstance(rule, TransmissionDelayRule):
        return [
            "infected: the number of infected nodes, which only grows; not infected: the rest.",
            "In the summary: the number and the share of infected nodes, the number of initial "
            "nodes and the time of the last infection. A single run also stores every node's "
            "infection time (empty if it was not infected) and the node that infected it.",
            "With a time limit T the infection times recorded are one cascade as the source "
            "observes it: the times up to T, and the nodes not infected by then.",
        ]
    return None


def _influence_hints(rule: InfluenceGraphRule, graph: Any, p: dict[str, Any]) -> list[str]:
    from . import analytic
    from .engines.e6_influence import influence_probabilities, per_node

    n = int(graph.n_nodes)
    first, later = per_node(p[rule.first], n, rule.first), per_node(p[rule.later], n, rule.later)
    degree = np.diff(np.asarray(graph.indptr))
    out = [f"{int(np.count_nonzero(degree))} of the {n} components influence at least one other; "
           "an outage of one of the others ends its branch of the cascade."]
    top = float(later.max())
    if top < 1.0:
        out.append(f"Every later propagation rate is below 1 (largest {top:.6g}): an outage causes "
                   "fewer than one further outage on average, so cascades die out; one outage of "
                   f"generation 1 or later is followed by at most {1.0 / (1.0 - top):.4g} outages "
                   "on average, itself included.")
    else:
        out.append(f"Some later propagation rate is 1 or more (largest {top:.6g}): outages of such "
                   "components cause at least one further outage on average, and a cascade can "
                   "take out a large part of the system.")
    if 0 < n <= MATRIX_HINT_NODES:
        g = np.zeros((n, n))
        g[np.repeat(np.arange(n), degree), np.asarray(graph.indices)] = influence_probabilities(graph)
        try:
            h0, h1 = analytic.influence_matrix(g, first), analytic.influence_matrix(g, later)
            size = float(analytic.influence_expected_outages(np.full(n, 1.0 / n), h0, h1).sum())
        except (ValueError, np.linalg.LinAlgError):
            out.append("The source's estimate of the expected cascade size (its Eq. 20) does not "
                       "exist for these values: the sum over generations does not converge.")
        else:
            out.append(f"The source's estimate of the cascade size after one initial outage of a "
                       f"random component (its Eq. 20) is {size:.4g}. It counts a component every "
                       "time it is marked, so it is an upper estimate of the simulated mean.")
    return out


def _delay_hints(rule: TransmissionDelayRule, graph: Any, p: dict[str, Any]) -> list[str]:
    from .engines.e2_delay import link_rates

    kind, delta = str(p[rule.transmission]), float(p[rule.delta])
    rates = link_rates(graph, str(p[rule.rates]), float(p[rule.rate_low]), float(p[rule.rate_high]))
    if rates.size == 0:
        return ["The network has no links: only the initial nodes are ever infected."]
    live = rates[rates > 0]
    out = []
    if live.size < rates.size:
        out.append(f"{rates.size - live.size} of the {rates.size} directed links have rate 0 and "
                   "never transmit.")
    if live.size == 0:
        return [*out, "No link transmits: only the initial nodes are ever infected."]
    lo, hi = float(live.min()), float(live.max())
    if kind == "exponential":
        out.append(f"Transmission rates from {lo:.4g} to {hi:.4g}: the mean delay of a link is 1/α, "
                   f"from {1.0 / hi:.4g} to {1.0 / lo:.4g}. Within a window T a link transmits "
                   "with probability 1 − exp(−αT).")
    elif kind == "rayleigh":
        out.append(f"Transmission rates from {lo:.4g} to {hi:.4g}: the mean delay of a link is "
                   f"√(π/(2α)), from {math.sqrt(math.pi / (2 * hi)):.4g} to "
                   f"{math.sqrt(math.pi / (2 * lo)):.4g}. Within a window T a link transmits with "
                   "probability 1 − exp(−αT²/2).")
    else:
        slow = int(np.count_nonzero(live <= 1.0))
        out.append(f"Transmission rates from {lo:.4g} to {hi:.4g}: no delay is shorter than "
                   f"δ = {delta:.4g}, and a link has not transmitted after a delay d with "
                   "probability (d/δ)^(−α). The mean delay is δα/(α − 1) for α above 1 and "
                   f"infinite otherwise; {slow} of the {live.size} transmitting links have α of 1 "
                   "or less. Set a time limit to see a given window.")
    return out


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to the source's results."""
    rule = spec.rule
    if not isinstance(rule, InfluenceGraphRule | TransmissionDelayRule):
        return []
    if getattr(graph, "kind", "none") != "static":
        return []
    try:
        if isinstance(rule, InfluenceGraphRule):
            return _influence_hints(rule, graph, p)
        return _delay_hints(rule, graph, p)
    except (ValueError, TypeError, KeyError):
        return []
