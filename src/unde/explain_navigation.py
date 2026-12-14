"""Plain-language explanation of greedy navigation (PM-158), headway control
of buses (PM-279) and diffusion with a source and a leak (PM-147).
Hooked into :mod:`unde.explain`; each function returns ``None`` (or nothing)
for rules that are not this module's.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic_navigation as results
from .spec import GreedyNavigationRule, HeadwayControlRule, ModelSpec, PumpedDiffusionRule

_RULES = (GreedyNavigationRule, HeadwayControlRule, PumpedDiffusionRule)


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if isinstance(rule, GreedyNavigationRule):
        return [
            "The nodes sit on a square lattice. Every node knows its lattice neighbours; these "
            "are its short-range connections.",
            "Every node also has q long-range contacts of its own. Each is another node picked "
            "at random, a node at lattice distance r with probability proportional to r^-α. With "
            "α = 0 any node is equally likely; the larger α, the closer the contacts.",
            "A message starts at a source and has to reach a target. Every holder knows where "
            "the target is on the lattice, and knows its own connections, but not the long-range "
            "contacts of anybody else.",
            "One step: the holder passes the message to the one among its lattice neighbours and "
            "long-range contacts that is closest to the target, counted in lattice steps. If "
            "several are equally close it picks one of them at random.",
            "A lattice neighbour is always one step closer, so the message gets closer at every "
            "step and never visits a node twice. A long-range contact is used only when it leads "
            "closer than that.",
            "The long-range contacts are not stored in the network: a node's contacts are drawn "
            "at the moment the message reaches it, which gives the same statistics as drawing "
            "everybody's contacts beforehand.",
            "Time counts forwarding steps. A run ends by itself when the message is at the "
            "target; no time limit is needed.",
        ]
    if isinstance(rule, HeadwayControlRule):
        return [
            "Buses of one line follow each other along a route with control points. The model "
            "follows, for every bus, how far it is from its scheduled arrival time: its "
            "deviation. The first bus keeps its schedule; all buses start on schedule.",
            "The headway of a bus is the time between it and the bus ahead: the scheduled "
            "headway H plus the difference of the two deviations.",
            "Without control ('none'): over each segment a bus loses β times its excess headway, "
            "because a bus that is late for the one ahead finds more passengers waiting, and "
            "gains time when it follows closely. On top of that every bus gets a random delay "
            "with standard deviation σ. Late buses get later, and the bus behind catches up.",
            "With headway control: at every control point a bus is held for a time that is "
            "shorter when its headway is too long and longer when it is too short. The holding "
            "is set so that the attraction is cancelled and reversed: over each segment a share "
            "α of the bus's excess headway is removed.",
            "In both cases one step moves every bus one segment on: its new deviation is a "
            "weighted mix of its own and that of the bus ahead, plus the random delay. With "
            "control the weights are 1 − α and α; without, 1 + β and −β.",
            "The equations describe buses that stay near their schedule. When a headway reaches "
            "0, two buses have bunched and the run ends there.",
            "Time counts control points. With control a run has no natural end; it stops after "
            "150 control points unless a step limit or time limit is set. No time limit is "
            "needed.",
        ]
    if isinstance(rule, PumpedDiffusionRule):
        return [
            "One node, the source, receives fluid at a constant rate of 1 per unit of time. All "
            "nodes start empty.",
            "Fluid moves along every link from the fuller end to the emptier end, at a rate "
            "equal to the difference of the two amounts (times the link weight, if links have "
            "weights).",
            "Every node loses fluid at a rate of γ times the amount it holds.",
            "Inflow, spreading and loss come to a balance: the amounts settle to a steady state, "
            "largest at the source and smaller the further away and the more links lead "
            "elsewhere.",
            "The steady amount at a node is read as the influence of the source on that node.",
            "Time is continuous. A run ends by itself when the steady state is reached; no time "
            "limit is needed.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not this module's."""
    if isinstance(rule, GreedyNavigationRule):
        return [
            "The lattice distance to the target: it falls by one with every lattice step and "
            "drops suddenly when a long-range contact is used.",
            "The scalar 'steps', the delivery time, against 'start_distance', the number of "
            "steps the lattice alone would need.",
            "The delivery time for different α on the same lattice, in an ensemble: it is "
            "smallest near α = 2. For small α the contacts reach far but are of no help close to "
            "the target; for large α they hardly reach further than the lattice links.",
            "The delivery time for lattices of different sizes: at α = 2 it grows like the "
            "square of the logarithm of the size, at other α like a power of the size.",
            "On the network picture: the trail of nodes that passed the message on, with jumps "
            "where long-range contacts were used.",
        ]
    if isinstance(rule, HeadwayControlRule):
        return [
            "The standard deviation of the headways: with control it levels off; without, it "
            "keeps growing, faster and faster.",
            "The smallest headway: the run ends when it reaches 0 (two buses have bunched).",
            "The root mean square deviation from the schedule: with control it still grows, but "
            "only like the fourth root of the number of control points.",
            "The scalar 'slack_needed': the extra time per segment that has to be built into "
            "the schedule so that no bus would have had to be held for a negative time.",
            "The effect of α: a small α corrects slowly and lets headways vary more, but needs "
            "less slack; α near 1/2 keeps headways most even.",
            "The node values 'deviation' and 'headway', one per bus: without control, late buses "
            "are followed by buses that run early.",
        ]
    if isinstance(rule, PumpedDiffusionRule):
        return [
            "The total amount: it rises to 1/γ, on every network and for every source.",
            "The amount at the source: it settles first, since fluid there drains both to the "
            "neighbours and through the leak.",
            "The node value 'steady_state': the influence of the source on each node. It falls "
            "with distance from the source, and falls faster across nodes with many links.",
            "The effect of γ: a large leak keeps the fluid near the source; a small leak lets it "
            "spread over the whole network before it is lost.",
            "A source next to a hub against a source on a chain: the hub passes most of what it "
            "receives to its many other neighbours.",
        ]
    return None


def _fmt(x: float) -> str:
    return f"{x:.4g}"


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the results of the sources say about the chosen parameters."""
    rule = spec.rule
    try:
        if isinstance(rule, HeadwayControlRule):
            return _headway_hints(rule, p)
        if getattr(graph, "kind", "none") != "static" or graph.n_nodes < 2:
            return []
        if isinstance(rule, GreedyNavigationRule):
            return _greedy_hints(rule, graph, p)
        if isinstance(rule, PumpedDiffusionRule):
            return _diffusion_hints(rule, graph, p)
    except (ValueError, TypeError, KeyError):
        return []  # refused by the parameter check; nothing to say
    return []


def _greedy_hints(rule: GreedyNavigationRule, graph: Any, p: dict[str, Any]) -> list[str]:
    alpha, q = float(p[rule.exponent]), int(p[rule.contacts])
    args = getattr(getattr(graph, "spec", None), "args", {}) or {}
    shape = [int(s) for s in args.get("shape", [])]
    out = []
    if len(shape) == 2:
        periodic = bool(args.get("periodic", True))
        mean = sum(s / 4 if periodic else (s * s - 1) / (3 * s) for s in shape)
        out.append(f"On this lattice two random nodes are {_fmt(mean)} lattice steps apart on "
                   "average: that is the delivery time without long-range contacts.")
    if q == 0:
        out.append("With q = 0 there are no long-range contacts: the message walks along the "
                   "lattice.")
    elif alpha == 2.0:
        out.append("α = 2 is the critical exponent: the expected delivery time grows only like the "
                   "square of the logarithm of the number of nodes (the source's main result).")
    else:
        b = results.greedy_lower_bound_exponent(alpha)
        out.append(f"With α = {_fmt(alpha)} no rule that uses only local knowledge can deliver "
                   f"faster than in a time proportional to n^{_fmt(b)} on an n × n lattice (Fig. 1b "
                   "of the source); only at α = 2 is the delivery time a power of log n.")
    return out


def _headway_hints(rule: HeadwayControlRule, p: dict[str, Any]) -> list[str]:
    alpha, beta = float(p[rule.gain]), float(p[rule.attraction])
    sigma, headway = float(p[rule.noise]), float(p[rule.headway])
    if not 0.0 < alpha < 1.0:
        return []  # refused by the parameter check
    if str(p[rule.control]) == "none":
        if sigma == 0.0:
            return ["Without random delays (σ = 0) every bus stays on schedule."]
        # without attraction the headway variance after s segments is 2 s sigma^2
        segments = (headway / (3.0 * sigma)) ** 2 / 2.0
        grow = results.schedule_deviation_amplification(beta, 16)
        return [f"Without control nothing pulls the headways back. Even without attraction "
                f"(β = 0) three standard deviations of a headway reach the scheduled headway after "
                f"about {_fmt(segments)} segments; the attraction makes it sooner: with "
                f"β = {_fmt(beta)} deviations from the schedule after 16 segments are "
                f"{_fmt(grow)} times those without it (Table I of the source)."]
    limit = sigma * float(np.sqrt(results.headway_variance_limit([1.0 - alpha, alpha])))
    out = [f"With control the standard deviation of the headways never exceeds "
           f"σ / √(α(1 − α)) = {_fmt(limit)}, however long the route (the bound the source gives "
           f"with its Result 2; its fit to simulations is 0.95 times that, "
           f"{_fmt(results.headway_sd_fit(alpha, sigma))}).",
           f"The source recommends a slack per segment of 3(α + β) times that standard "
           f"deviation: {_fmt(results.headway_recommended_slack(alpha, beta, results.headway_sd_fit(alpha, sigma)))}."]
    if 3.0 * limit >= headway:
        out.append(f"Three standard deviations of the headway ({_fmt(3 * limit)}) are not small "
                   f"against the scheduled headway {_fmt(headway)}: some buses may still bunch.")
    return out


def _diffusion_hints(rule: PumpedDiffusionRule, graph: Any, p: dict[str, Any]) -> list[str]:
    leak = float(p[rule.leak])
    if getattr(graph, "directed", False) or not leak > 0.0:
        return []
    degree = float(np.asarray(graph.out_strength, np.float64).mean())
    out = [f"The total amount settles at 1/γ = {_fmt(1.0 / leak)}; the steady state is reached "
           f"after a time of about {_fmt(28.0 / leak)}."]
    out.append(f"The mean degree of this network is {_fmt(degree)}. The source sets γ to about "
               "the mean degree of its network (γ = 8): a node then loses about as much through "
               "the leak as it passes to its neighbours. "
               + ("Here γ is much larger: almost all fluid is lost at the source."
                  if leak > 4.0 * degree else
                  "Here γ is much smaller: the fluid spreads far before it is lost."
                  if leak < degree / 4.0 else "Here γ is of that order."))
    return out


def blocking(spec: ModelSpec, rule: Any, graph: Any, p: dict[str, Any], max_time: float | None) -> list[str]:
    """What stops a run of one of these models before it starts and is found
    only when the engine prepares the run (a network that is not a
    two-dimensional lattice for greedy navigation, negative link weights for
    the diffusion), as sentences for the check an interface makes.  Empty for
    every other model."""
    if not isinstance(rule, _RULES):
        return []
    from .engines import engine_for
    from .engines.stepped import SteppedEngine

    engine = engine_for(spec.engine, rule)
    assert isinstance(engine, SteppedEngine)
    if getattr(graph, "kind", "none") not in engine.substrate_kinds:
        return []  # reported by the general check of the network
    if getattr(graph, "directed", False):
        return []  # reported by the general check of the network
    try:
        engine.check_params(spec, p, rule)
    except ValueError:
        return []  # reported by the general parameter check
    try:
        engine._check(spec, graph, p, rule)
    except ValueError as exc:
        return [str(exc).removeprefix(f"{spec.id}: ").capitalize() + "."]
    return []
