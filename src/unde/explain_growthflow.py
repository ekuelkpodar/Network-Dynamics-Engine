"""Explanations for the Kardar-Parisi-Zhang interface (PM-245) and for the
adaptive tube network of Physarum (PM-249).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

import math
from typing import Any

from . import analytic
from .spec import AdaptiveFlowRule, ModelSpec, OdeRule


def _interface(rule: Any) -> bool:
    return isinstance(rule, OdeRule) and rule.system == "interface-growth"


def _tubes(rule: Any) -> bool:
    return isinstance(rule, AdaptiveFlowRule)


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if _interface(rule):
        return [
            "The model follows the height h of a surface above every point of a line: think of "
            "the edge of a growing deposit, a burning front or a spreading colony. There is no "
            "network; the line is closed into a ring of L sites a distance Δx apart.",
            "Three things change the height: dh/dt = ν ∂²h/∂x² + (λ/2)(∂h/∂x)² + noise.",
            "Smoothing (ν): a site that is lower than its neighbours rises and one that is "
            "higher sinks, as a surface tension would do.",
            "Sideways growth (λ): the surface grows along its local normal, so a tilted piece "
            "gains height faster than a flat one, in proportion to the square of its slope. "
            "This is the term that makes the equation nonlinear; with λ = 0 it is absent.",
            "Noise (D): material arrives at random, independently at every place and time.",
            "The surface starts flat (unless initial heights are given) and roughens. Its width, "
            "the root mean square deviation of the height from its mean, grows as a power of "
            "time: as t^(1/3) with the nonlinear term and as t^(1/4) without. When height "
            "differences have spread over the whole ring the width stops growing; its final "
            "value grows as the square root of the length of the ring in both cases.",
            "The source gives the equation for a continuous line and solves it by analysis. The "
            "sites, their spacing, the periodic boundary, the time step and the way slopes are "
            "computed from neighbouring sites are this library's numerical method, not the "
            "source's.",
            "The equation has no end of its own: a run needs a time limit. The time step Δt "
            "must be short (ν·Δt/Δx² at most 0.125), and for very strong λ or noise the method "
            "can become unstable; the run then stops with a message that says so.",
        ]
    if _tubes(rule):
        return [
            "Every link of the network is a tube with a fixed length (its link weight, or 1) and "
            "a conductivity D that changes during the run: a wide tube has a high conductivity.",
            "A fixed flow, one unit, enters the network at the source node and leaves it at the "
            "sink node: the two food sources between which the slime mould pumps its fluid.",
            "At every moment the flow divides over the tubes as a current divides over "
            "resistors: the pressures of the nodes are solved from the condition that what "
            "flows into a node flows out of it, and the flux through a tube is Q = (D/length) × "
            "the pressure difference between its ends.",
            "Then every conductivity adapts: dD/dt = f(|Q|) − D. A tube without flux decays (to "
            "a third in about one time unit); flux makes it grow, by f(Q) = Q^µ or by the "
            "saturating f(Q) = (1 + a) Q^µ / (1 + a Q^µ). A wider tube takes a larger share of "
            "the flow, which makes it wider still.",
            "Dead ends carry no flux and vanish first. Among routes that compete for the same "
            "flow the outcome depends on f: with Q^µ and µ > 1 one route wins, and which one "
            "depends on the start; with µ = 1 the shortest route always wins; with µ < 1 all "
            "routes remain, shorter ones wider. With the saturating f, routes of similar "
            "length can remain side by side when a is large.",
            "A tube whose conductivity has fallen to the small value 'thin' or below is "
            "reported as vanished. This is bookkeeping only: the tube stays in the equations.",
            "Time advances in steps of δt by the source's semi-implicit scheme, "
            "D ← (D + δt·f(|Q|)) / (1 + δt), with one solution of the pressures per step.",
            "The equations have no end of their own: a run needs a time limit. They are "
            "deterministic; runs differ only in the initial conductivities (drawn at random "
            "between start_low and start_high unless given) and, if the two end nodes are not "
            "given, in which two nodes are drawn.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not this module's."""
    if _interface(rule):
        return [
            "width: the root mean square deviation of the height from its mean. On a "
            "logarithmic plot against time it rises along a straight line and then levels off.",
            "mean_height: the average height. Noise alone does not move it on average; the "
            "nonlinear term makes a rough interface advance (or recede, for negative λ).",
            "steepest_slope: the largest height difference between neighbouring sites divided "
            "by Δx. If it grows without bound the numerical method is failing.",
            "growth_exponent (in the summary): the exponent fitted to the width over the last "
            "nine tenths of the run. Compare with 1/3 (nonlinear) and 1/4 (linear); it is "
            "lower once the width levels off.",
            "stationary_width (in the summary): the width the ring will end with, the same with "
            "and without the nonlinear term. The final heights of all sites are stored with a "
            "single run.",
        ]
    if _tubes(rule):
        return [
            "remaining tubes: the number of tubes whose conductivity is above 'thin'. It drops "
            "when the dead ends vanish and again when competing routes are sorted out.",
            "length of remaining tubes: their lengths added up. When only one route is left "
            "this is the length of that route; compare shortest_path_length in the summary.",
            "pressure difference: the pressure at the source minus that at the sink, which is "
            "the resistance of the whole network to the unit flow.",
            "largest rate of change: the largest |f(|Q|) − D| over the tubes. Close to zero "
            "when the network has settled.",
            "only_shortest_path_remains (in the summary): 1 when the remaining tubes add up to "
            "exactly the shortest route between source and sink. The final conductivity and "
            "flux of every tube and the pressure of every node are stored with a single run.",
        ]
    return None


def _interface_hints(p: dict[str, Any]) -> list[str]:
    nu, lam, noise, dx = (float(p[k]) for k in ("nu", "lam", "D", "dx"))
    sites = int(float(p["sites"]))
    if not (nu > 0 and dx > 0 and sites >= 3):
        return []
    nonlinear = lam != 0 and noise > 0
    chi, z, beta = analytic.kpz_exponents(nonlinear)
    out = [f"{'With' if nonlinear else 'Without'} the nonlinear term the source's exponents for a "
           f"line are: width ~ t^{beta:.3g} while it grows, final width ~ (length)^{chi:.3g}, time "
           f"to level off ~ (length)^{z:.3g}."]
    if noise > 0:
        w2 = analytic.kpz_stationary_width_squared(sites, dx, nu, noise)
        slow = (sites * dx) ** 2 / (4.0 * math.pi ** 2 * nu)
        text = (f"On this ring the width ends at {math.sqrt(w2):.3g} (the same with and without the "
                f"nonlinear term). The slowest ripple of the linear equation dies out in "
                f"{slow:.3g} time units")
        if nonlinear:
            g = analytic.kpz_coupling(nu, lam, noise)
            text += (f"; with the nonlinear term (the source's coupling λ²D/ν³ is {g:.3g} per unit "
                     "length) the width levels off sooner, after a time that grows as (length)^1.5 "
                     "and not as its square")
        out.append(text + ".")
    else:
        out.append("D = 0: no noise. The equation is deterministic and smooths the initial profile "
                   "(the source's Eq. 4); from a flat start nothing happens.")
    return out


def _tube_hints(graph: Any, p: dict[str, Any]) -> list[str]:
    mu, a = float(p["mu"]), float(p["a"])
    if not mu > 0:
        return []
    if p["response"] == "power":
        if mu > 1:
            out = [f"f(Q) = Q^µ with µ = {mu:g} > 1: of several routes that compete, one remains. "
                   "Which one depends on the start: of two tubes between the same nodes the one "
                   "with the greater D^(µ−1)/length^µ at the start wins, so the shortest route is "
                   "found only from a nearly uniform start."]
        elif mu == 1:
            out = ["f(Q) = Q (µ = 1): the shortest route remains, whatever the start. Routes of "
                   "exactly equal length remain together. The sorting is slow when lengths are "
                   "close: a route longer by the share s fades over about 1/s time units."]
        else:
            both = analytic.physarum_two_tube_equilibrium(mu, 1.0, 1.1)
            out = [f"f(Q) = Q^µ with µ = {mu:g} < 1: all routes between source and sink remain, "
                   f"shorter ones wider, whatever the start. Example: two tubes of lengths 1 and "
                   f"1.1 between the same nodes end at conductivities {both[0]:.3g} and "
                   f"{both[1]:.3g}."]
    else:
        if mu <= 1:
            return ["The source uses the saturating response with µ > 1 only; with µ ≤ 1 it has "
                    "not been studied there."]
        ac = analytic.physarum_coexistence_threshold(mu, 1.0, 1.1)
        side = "above" if a > ac else "not above"
        out = [f"Saturating response with µ = {mu:g}: two routes whose lengths differ by 10% can "
               f"both remain when a exceeds {ac:.4g} (the source reports 24.73 for µ = 3); "
               f"a = {a:g} is {side} that. The closer the lengths, the lower the value needed. "
               "Above it a strongly unequal start can still leave one route only."]
    if getattr(graph, "kind", "none") == "static" and graph.weights is None:
        out.append("This network has no link weights: every tube has length 1, and the shortest "
                   "route is the one with the fewest links. Often several routes are equally "
                   "short; they then remain together.")
    return out


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to the source's results."""
    try:
        if _interface(spec.rule):
            return _interface_hints(p)
        if _tubes(spec.rule):
            return _tube_hints(graph, p)
    except (ValueError, TypeError, KeyError):
        return []
    return []
