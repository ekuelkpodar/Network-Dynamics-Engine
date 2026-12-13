"""Explanations for the power dispatch cascade (PM-081).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic
from .spec import DispatchCascadeRule, ModelSpec


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, DispatchCascadeRule):
        return None
    return [
        "The network is a power transmission grid. A node can have a generator (with a largest "
        "power it can produce), a load (a power demand), both or neither. A link is a "
        "transmission line with a largest power flow it can carry; its link weight, if the "
        "network has weights, is its susceptance (how easily it carries power; 1 without "
        "weights).",
        "The total demand is set as a multiple of the total generation limit (the level "
        "P_D/P_C) and divided over the load nodes in the given proportions. With γ above 1 "
        "each node's demand is multiplied once, at the start, by a random number between "
        "2 − γ and γ.",
        "Dispatch: an operator chooses how much every generator produces and how much of every "
        "load is served. The power must spread over the lines as the DC power flow equations "
        "say (it cannot be steered line by line), no line may carry more than its limit, no "
        "generator more than its limit, and no load receives more than it demands. Among all "
        "such choices the operator takes one of least cost, where a unit of load left unserved "
        "costs W times a unit of generation: with W above 1 as much load as possible is "
        "served.",
        "Load that cannot be served is shed: this is the blackout. It happens when the demand "
        "exceeds what the generators can produce, or when line limits stop the power from "
        "reaching a load.",
        "Outages: after a dispatch every line whose flow is within the margin (1%) of its limit "
        "counts as overloaded and goes out of service with probability p₁. Then the dispatch "
        "is made again on the lines that are left, which can bring further lines to their "
        "limit.",
        "The run ends by itself with the first dispatch after which no line goes out; no time "
        "limit is needed. One round is one dispatch and one test of the overloaded lines.",
        "Often several dispatches cost the same (for example, when generation falls short it "
        "does not matter for the cost which loads are shed), and which lines end up at their "
        "limit depends on the one taken. The source notes this dependence on the numerical "
        "method. Here the one returned by the dual simplex method is used: the load shed by a "
        "single dispatch does not depend on it, the course of the outages can.",
        "Only the fast cascade on a fixed network is modelled, as in the source paper. The slow "
        "growth of demand and the upgrading of lines of the full OPA model are in other papers "
        "and are not part of this model.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not this module's."""
    if not isinstance(rule, DispatchCascadeRule):
        return None
    return [
        "load shed: the share of the total demand that is not served by the present dispatch "
        "(the source's P_S/P_D). The value at round 0 is the shed before any line is lost.",
        "lines out: the number of lines that have gone out of service.",
        "overloaded lines: the number of lines within the margin of their limit in the present "
        "dispatch; these are the ones tested for an outage in the next round.",
        "largest loading: the largest ratio of flow to limit over all lines (the source's "
        "M_max); 1 means a line is at its limit.",
        "In the summary: the load shed at the end and before any outage, the number of lines "
        "out and of rounds with an outage, the power demanded and served, and the demand as a "
        "multiple of the generation limit. A single run also stores, for every node, its "
        "demand, served load and generation, and for every line its final flow, its loading "
        "and the round in which it went out (−1 if it stayed in service).",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to the source's results."""
    rule = spec.rule
    if not isinstance(rule, DispatchCascadeRule):
        return []
    try:
        level = float(p[rule.level])
        p1, gamma, price = float(p[rule.outage]), float(p[rule.spread]), float(p[rule.price])
        capacity = np.asarray(p[rule.capacity], np.float64)
        share = np.asarray(p[rule.demand], np.float64)
        shed = analytic.dispatch_shed_at_generation_limit(level)
    except (ValueError, TypeError, KeyError):
        return []
    total = float(capacity.sum())
    out = [f"{int(np.count_nonzero(capacity > 0))} nodes generate (at most {total:.6g} together) and "
           f"{int(np.count_nonzero(share > 0))} nodes have load; the total demand is {level:.6g} "
           f"times the generation limit, {level * total:.6g}."]
    if price <= 1.0:
        out.append(f"W = {price:.6g} is not above 1: serving load costs more than shedding it, so "
                   "the dispatch serves nothing. The source uses W = 100.")
    elif level <= 1.0:
        out.append("The demand is within the generation limit (the source's first transition is at "
                   "P_D/P_C = 1): load is shed only where line limits keep the power from "
                   "reaching it.")
    else:
        out.append(f"The demand exceeds the generation limit: at least {shed:.3g} of it "
                   "(1 − 1/level) is shed whatever the lines do. Line limits and outages can "
                   "add to that.")
    if p1 == 0.0:
        out.append("p₁ = 0: no line ever goes out; the run is a single dispatch.")
    elif p1 < 1.0:
        out.append(f"p₁ = {p1:.6g}: an overloaded line survives a round with probability "
                   f"{1.0 - p1:.6g}; the run ends at the first round in which every overloaded "
                   "line survives, so lines at their limit can remain in service.")
    if gamma > 1.0:
        out.append(f"γ = {gamma:.6g}: each node's demand varies by a factor between "
                   f"{2.0 - gamma:.6g} and {gamma:.6g} (standard deviation "
                   f"{(gamma - 1.0) / np.sqrt(3.0):.3g} of its mean), drawn anew in every run.")
    else:
        note = "γ = 1: no load fluctuation"
        out.append(note + (". With p₁ = 0 or 1 the run is then fully determined by the "
                           "parameters; the seed changes nothing." if p1 in (0.0, 1.0) else "."))
    return out
