"""Plain-language explanation of the order-up-to retailer with correlated
demand (PM-141) and of adaptive walks on an uncorrelated fitness landscape
(PM-207).  Hooked into :mod:`unde.explain`; each function returns ``None``
(or nothing) for rules that are not this module's.
"""

from __future__ import annotations

import math
from typing import Any

from . import analytic_supply as results
from .spec import AdaptiveWalkRule, ModelSpec, OrderUpToRule


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if isinstance(rule, OrderUpToRule):
        return [
            "The model is one retailer and the supplier the retailer orders from, not a "
            "network. Time moves in periods (weeks, say).",
            "Demand has memory: the demand of a period is a constant d, plus the share ρ of "
            "the demand of the period before, plus a random amount with standard deviation σ. "
            "With ρ above 0 a busy period tends to be followed by another busy period. Over a "
            "long time the demand averages d / (1 - ρ).",
            "At the start of every period the retailer places an order, knowing the demands "
            "up to the period before. The goods arrive ν periods later, so the order has to "
            "cover the demand of the next ν + 1 periods.",
            "The retailer orders the amount that keeps the expected cost of holding stock and "
            "of running short as low as possible. That amount is the demand of the last "
            "period (replacing what was sold) plus a multiple a of the last change in demand: "
            "after a rise the retailer expects more demand in every one of the coming periods "
            "and orders for all of them at once; after a fall the retailer orders less than "
            "was sold.",
            "The multiple is a = ρ (1 - ρ^(ν+1)) / (1 - ρ). It grows with the delivery time ν "
            "and is 0 for demand without memory (ρ = 0), when the order simply repeats the "
            "last demand.",
            "As in the source, an order can be negative: stock is then sent back at no cost.",
            "A run starts with the demand in its long-run state and ends by itself after the "
            "given number of periods; no time limit is needed.",
        ]
    if isinstance(rule, AdaptiveWalkRule):
        return [
            "The model has no network to choose. It works on the set of all sequences of N "
            "positions, each holding one of B letters (B^N sequences in all). Two sequences "
            "are neighbours when they differ at exactly one position, so every sequence has "
            "(B - 1) N neighbours.",
            "Every sequence gets a fitness between 0 and 1, drawn at random and independently "
            "of all others: knowing the fitness of a sequence says nothing about its "
            "neighbours. This is the most rugged landscape possible. Every run draws a new one.",
            "A population is taken to sit at one sequence. In every step it looks at the "
            "neighbours of that sequence and moves to one that is fitter: with move 'random' "
            "to any of the fitter neighbours with equal probability, with move 'fittest' to "
            "the fittest of them.",
            "The walk starts at the least fit sequence of the landscape (start 'lowest') or at "
            "a sequence picked at random (start 'random').",
            "The walk ends by itself when no neighbour is fitter: it has reached a local "
            "optimum. No time limit is needed. A walk that starts on a local optimum ends "
            "at once, with length 0.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not this module's."""
    if isinstance(rule, OrderUpToRule):
        return [
            "The two series 'demand' and 'order': with ρ above 0 the orders overshoot every "
            "swing of the demand, one period later.",
            "The scalar 'variance_ratio': the variance of the orders over that of the demand, "
            "measured over the run. Above 1 is the bullwhip effect. 'variance_ratio_theory' is "
            "the long-run value from the source's formula; the measured value scatters around "
            "it and comes closer in longer runs.",
            "Longer delivery times ν raise the ratio; so does ρ closer to 1.",
            "'negative_orders' counts the periods in which stock was sent back, and "
            "'negative_demands' the periods in which the random demand fell below zero. The "
            "source assumes the second does not happen (σ much smaller than d).",
        ]
    if isinstance(rule, AdaptiveWalkRule):
        return [
            "The series 'relative rank': the share of all sequences that are no fitter than "
            "the present one. It climbs towards 1 in a few steps.",
            "The series 'fitter neighbours': how many ways upward are left. It roughly halves "
            "with every step of a 'random' walk, and the walk ends when it reaches 0.",
            "The scalar 'walk_length': the number of steps taken. Walks are short, about the "
            "logarithm of the number of neighbours.",
            "The scalars 'rank' and 'at_global_optimum': the walk nearly always ends on a "
            "local optimum that is not the fittest sequence.",
            "The scalars 'local_optima' and 'local_optima_expected': how many local optima "
            "the landscape of this run has, and the expected number B^N / ((B - 1) N + 1).",
        ]
    return None


def _fmt(x: float) -> str:
    return f"{x:.4g}"


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the source's formulas say about the chosen values."""
    rule = spec.rule
    try:
        if isinstance(rule, OrderUpToRule):
            return _order_hints(rule, p)
        if isinstance(rule, AdaptiveWalkRule):
            return _walk_hints(rule, p)
    except (ValueError, TypeError, KeyError, OverflowError, ZeroDivisionError):
        return []  # refused by the parameter check; nothing to say
    return []


def _order_hints(rule: OrderUpToRule, p: dict[str, Any]) -> list[str]:
    d, rho = float(p[rule.mean]), float(p[rule.correlation])
    sigma, nu = float(p[rule.noise]), float(p[rule.lead_time])
    weight = results.order_up_to_signal_weight(rho, nu)
    ratio = results.order_up_to_amplification(rho, nu)
    demand = results.correlated_demand_variance(rho, sigma)
    orders = results.order_up_to_order_variance(rho, sigma, nu)
    level = results.correlated_demand_mean(d, rho)
    out = [f"Long-run demand: mean {_fmt(level)}, variance {_fmt(demand)}. Long-run variance of "
           f"the orders (the source's Eq. 3.5): {_fmt(orders)}, which is {_fmt(ratio)} times that "
           f"of the demand. The order is the last demand plus {_fmt(weight)} times its last change."]
    if rho > 0.0:
        limit = 1.0 + 2.0 * rho / (1.0 - rho)
        out.append("The source's Theorem 1 applies (0 < ρ < 1): orders vary more than demand, "
                   f"and more with every extra period of delivery time, up to {_fmt(limit)} "
                   "times for very long delivery times.")
    elif rho == 0.0:
        out.append("With ρ = 0 the demand has no memory: every order repeats the last demand "
                   "and the two variances are equal.")
    else:
        out.append("With ρ below 0 a busy period tends to be followed by a quiet one and the "
                   "orders vary less than the demand. The source's theorem covers 0 < ρ < 1 only.")
    spread = math.sqrt(demand)
    if spread > 0.0 and level < 3.0 * spread:
        out.append("The mean demand is less than three standard deviations above zero: negative "
                   "demands will occur. The source assumes σ much smaller than d so that they "
                   "do not.")
    return out


def _walk_hints(rule: AdaptiveWalkRule, p: dict[str, Any]) -> list[str]:
    n, b = float(p[rule.sites]), float(p[rule.letters])
    if n != int(n) or b != int(b) or n < 1 or b < 2:
        return []
    total, d = int(b) ** int(n), (int(b) - 1) * int(n)
    out = [f"{total} sequences with {d} neighbours each. A sequence is a local optimum with "
           f"probability 1 / {d + 1}, so about {_fmt(results.uncorrelated_local_optima(n, b))} "
           "local optima are expected (the source's Eqs. 1, 2 and 4)."]
    if d >= 3 and p[rule.move] == "random" and p[rule.start] == "lowest":
        out.append("The source's estimate of the length of a walk from the least fit sequence "
                   f"is log2({d} - 1) = {_fmt(results.adaptive_walk_length_bound(d))} steps. It is "
                   "a rough estimate: in runs the average was within half a step of it for 12 to "
                   "28 neighbours and up to a step longer for fewer.")
    if d >= 2 and p[rule.move] == "fittest" and p[rule.start] == "lowest":
        stop = results.greedy_walk_first_stop_probability(d)
        text = ("The source states that a greedy walk from the least fit sequence is less than "
                "2 steps long on average, and estimates that it ends after its first step with "
                f"probability about {_fmt(stop)}. That estimate puts the fittest neighbour at "
                "its average rank; runs give a higher share")
        if int(b) == 2:
            text += (f", {_fmt(results.greedy_walk_first_stop_exact(d))} (D / (2D - 1), worked "
                     "out here, not in the source)")
        out.append(text + ".")
    return out
