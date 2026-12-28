"""Explanations for the models of batch B13 (engine E13, network equation solvers).

:mod:`unde.explain` asks this module after :mod:`unde.explain_b12`; each
function returns ``None`` for every other model.  Each model's sentences
are kept in :data:`HOW` and :data:`WATCH`, keyed by the rule's kind, as
functions of the spec and the rule.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .spec import ModelSpec

Lines = Callable[[ModelSpec, Any], list[str]]
HOW: dict[str, Lines] = {}
WATCH: dict[str, Lines] = {}


def sym(spec: ModelSpec, name: str) -> str:
    """The symbol of parameter ``name``."""
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    f = HOW.get(getattr(rule, "kind", ""))
    return None if f is None else f(spec, rule)


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not one of this module's."""
    f = WATCH.get(getattr(rule, "kind", ""))
    return None if f is None else f(spec, rule)


# ------------------------------------------------------------------ PM-324 Hughes crowd
def _hughes_how(spec: ModelSpec, rule: Any) -> list[str]:
    a = sym(spec, rule.speed_param)
    if rule.law == "linear":
        speed = (f"Everyone walks at a speed set by the crowd around them: {a} minus "
                 f"{sym(spec, rule.slope_param)} times the density, so walking stops when the "
                 "crowd is packed solid.")
    else:
        speed = (f"Everyone walks at a speed set by the crowd around them: the free speed {a} up "
                 f"to a density {sym(spec, rule.rho_trans_param)}, then falling as one over the "
                 f"square root of the density up to {sym(spec, rule.rho_crit_param)}, then "
                 f"faster still to a standstill at {sym(spec, rule.rho_max_param)}.")
    floor = {"corridor": "a straight corridor with the exit at the far end",
             "around_pillar": "a wide passage with a round pillar in the middle to walk around, "
                              "and the exit at the far end",
             "to_pillar": "a passage with a round barrier in the middle that is itself the goal, "
                          "as at the pillars of the Jamarat Bridge"}[rule.scenario]
    out = [
        f"The crowd is treated as a continuous density of people on a floor: {floor}.",
        f"People keep arriving at the near end at density {sym(spec, rule.inflow_param)}.",
        speed,
        "Each person heads the way that reaches the goal soonest, judged on the crowd as it is "
        "at that moment: the remaining travel time is worked out over the whole floor, and "
        "everyone walks straight down its slope.",
    ]
    if rule.discomfort:
        if rule.discomfort_as_printed:
            out.append("Very dense patches change how routes are valued through a discomfort "
                       "factor, entered as the source's equation prints it (dividing the travel "
                       "time), which in fact makes dense patches look cheaper.")
        else:
            out.append("Very dense patches count extra: travel time there is multiplied by a "
                       "discomfort factor that grows without limit near the jam density, so "
                       "people steer round crushes.")
    out.append("Nobody is created or lost on the way: the density changes only by people "
               "walking in and out of each patch of floor.")
    return out


def _hughes_watch(spec: ModelSpec, rule: Any) -> list[str]:
    out = [
        "leaving per second against entering per second: they meet once the flow has settled.",
        "largest density: whether the crowd stays thin or packs up somewhere.",
    ]
    if rule.scenario == "corridor":
        out.append("No corridor passes more than A^2/(4B) people per metre of width each second; "
                   "a bump in a thin crowd drifts forward, in a dense crowd it travels back.")
    elif rule.scenario == "around_pillar":
        out.append("The final density map: crowded at the pillar's sides (up to four times the "
                   "density far away), nearly empty just in front of and behind it.")
    else:
        out.append("The final density map: a light crowd bunches on the side of the barrier it "
                   "comes from and leaves the far side empty.")
    return out


HOW["hughes-crowd"] = _hughes_how
WATCH["hughes-crowd"] = _hughes_watch


# ------------------------------------------------------------------ PM-438 mean field game on a graph
def _mfg_how(spec: ModelSpec, rule: Any) -> list[str]:
    kappa, c, ct = (sym(spec, n) for n in (rule.kappa_param, rule.aversion_param,
                                           rule.terminal_aversion_param))
    start = ("spread evenly over the nodes" if rule.start_spread
             else f"at node {sym(spec, rule.start_param)}")
    return [
        f"A huge crowd of identical players starts {start} of the network.",
        "Each player chooses how fast to hop to each neighbouring node. Hopping costs the square "
        f"of the speed, scaled up by 1 + {kappa} times the share of the crowd at the node being "
        "left, so leaving a crowded node is dearer.",
        f"Every moment spent at a node costs {c} times the share of the crowd there.",
        f"When time {sym(spec, rule.horizon_param)} runs out, the player at node "
        f"{sym(spec, rule.target_param)} wins {sym(spec, rule.prize_param)}, and everyone loses "
        f"{ct} times the share of the crowd at their final node.",
        "Each player plans the best hops against the crowd's movements, and the crowd's "
        "movements are what everyone's plans add up to. The run searches for the plan and crowd "
        "that agree: guess the crowd, work out the best plan backwards from the end, move the "
        "crowd forwards under that plan, blend it into the guess and repeat.",
    ]


def _mfg_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "change of the distribution: falls towards zero as the plan and the crowd agree (the "
        "equilibrium).",
        "share at the target at the horizon: how much of the crowd reaches the prize; crowd "
        "aversion and congestion keep it below one.",
        "Whatever the starting guess, the same equilibrium comes out: crowd aversion makes it "
        "unique.",
    ]


HOW["graph-mfg"] = _mfg_how
WATCH["graph-mfg"] = _mfg_watch


# ------------------------------------------------------------------ PM-370 vertex model
def _vertex_how(spec: ModelSpec, rule: Any) -> list[str]:
    lam, gam = sym(spec, rule.tension_param), sym(spec, rule.contractility_param)
    return [
        f"A flat sheet of cells is drawn as polygons that share their edges and corners, "
        f"starting from a {sym(spec, rule.start_side_param)} by "
        f"{sym(spec, rule.start_side_param)} honeycomb that repeats at its edges.",
        f"Each cell has an energy: half the squared gap between its area and its preferred "
        f"area, plus {gam}/2 times its perimeter squared (contraction of its rim), plus "
        f"{lam}/2 times its perimeter (the tension of its junctions, shared with each "
        "neighbour).",
        "The corners, and the size of the whole sheet, move until the total energy is as low "
        f"as it goes (relative change below {sym(spec, rule.tolerance_param)}).",
        f"One cell at a time, picked at random, doubles its preferred area in "
        f"{sym(spec, rule.growth_steps_param)} small steps and is then cut in two along a "
        "random direction through its middle; the daughters start again from the preferred "
        f"area. This repeats {sym(spec, rule.divisions_param)} times.",
        f"An edge shorter than {sym(spec, rule.t1_length_param)} is replaced by a new edge at "
        "right angles, so the four cells around it swap neighbours (a T1 process); a three-"
        f"sided cell smaller than {sym(spec, rule.t2_area_param)} is removed and its corners "
        "merged (a T2 process).",
    ]


def _vertex_watch(spec: ModelSpec, rule: Any) -> list[str]:
    lam, gam = sym(spec, rule.tension_param), sym(spec, rule.contractility_param)
    return [
        "share of hexagons: falls from one as cells divide, and settles where tension and "
        "contractility put it; pentagons, hexagons and heptagons dominate.",
        f"With {lam} below about -7.4 {gam} the sheet is soft: every cell takes its preferred "
        f"area and the perimeter -{lam}/(2 {gam}), and the energy per cell is "
        f"-{lam}^2/(8 {gam}).",
        "Cells with more sides are bigger on average (Lewis's law).",
        "T1 and T2 counts: how often cells swap neighbours or vanish.",
    ]


HOW["vertex-model"] = _vertex_how
WATCH["vertex-model"] = _vertex_watch
