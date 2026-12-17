"""Plain-language explanations of the network of tipping elements (PM-206), the
population of quadratic integrate-and-fire neurons (PM-185) and swarmalators
(PM-184).  Hooked into :mod:`unde.explain`; each function returns ``None`` (or
nothing) for every other model.
"""

from __future__ import annotations

import math
from typing import Any

from . import analytic_oscillators as closed
from .spec import AgentRule, ModelSpec, OdeRule, TippingCascadeRule

_QIF = ("qif-network", "qif-rate")


def _kind(rule: Any) -> str | None:
    if isinstance(rule, TippingCascadeRule):
        return "tipping"
    if isinstance(rule, OdeRule) and rule.system in _QIF:
        return rule.system
    if isinstance(rule, AgentRule) and rule.model == "swarmalators":
        return "swarmalators"
    return None


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    kind = _kind(rule)
    if kind == "tipping":
        return [
            "Every node holds one number, its state. Left alone a node rests in one of two states, a "
            "lower and an upper one, like a lake that is either clear or turbid.",
            "Each node also has a control parameter that pushes its state upwards. While the push is "
            "small the lower resting state shifts only a little. At a critical push, the tipping point, "
            "the lower resting state ceases to exist and the node moves to the upper one. It stays "
            "there even if the push is taken away again.",
            "Nodes push each other: a link from u to v adds the coupling strength d times the state of "
            "u to the control parameter of v. A node in the upper state therefore pushes the nodes it "
            "points to much harder than a node in the lower state. On an undirected network every "
            "link works both ways.",
            "A run is one experiment. All nodes start in the lower state with no push. The control "
            "parameter of one start node is raised by a small amount Δr, and the system is left to "
            "settle until no state changes faster than ε. This is repeated until, after settling, at "
            "least one node has tipped.",
            "Once the start node tips, the nodes it points to feel a stronger push. If that is enough "
            "they tip too and push their own neighbours: a cascade. The run ends when everything has "
            "settled.",
            "Nothing is random except the choice of the start node (and the network, if it is a random "
            "one).",
        ]
    if kind in _QIF:
        out = [
            "There is no network of links: a large population of nerve cells in which every cell "
            "excites all the others equally.",
            "Each cell has a membrane potential V that changes at the rate V² plus its input. If the "
            "input is positive V runs off to infinity in a finite time: the cell fires, and V starts "
            "again from minus infinity. If the input is negative the cell sits at a resting potential "
            "and is silent.",
            "The input of a cell has three parts: a constant part that differs from cell to cell (spread "
            "around η̄ with width Δ, with a few cells far out on either side), the stimulus I(t) that is "
            "the same for all, and J times the firing rate of the whole population at that moment.",
        ]
        if kind == "qif-network":
            out += [
                "The run follows every cell. Potentials are advanced in small time steps; a cell whose "
                "potential passes a large value V_p is counted as firing shortly afterwards and put "
                "back at −V, as in the source's own simulations.",
                "The recurrent input at any moment is the number of spikes of the population during the "
                "last τ time units, per cell and per unit of time.",
            ]
        else:
            out += [
                "For infinitely many cells the source shows that the firing rate r of the population and "
                "its mean potential v obey two equations exactly: dr/dt = Δ/π + 2rv and "
                "dv/dt = v² + η̄ + Jr + I(t) − π²r². This variant integrates those two equations instead "
                "of following the cells.",
                "The term 2rv is what ordinary firing-rate models lack: a rising mean potential brings "
                "many cells to fire together, which shows as a burst and then damped oscillations of "
                "the rate.",
            ]
        out.append("All cells start at the same potential V₀. Nothing is random: the same settings always "
                   "give the same run. The run stops at the time limit you set.")
        return out
    if kind == "swarmalators":
        return [
            "There is no network: units move in the plane and each also has a phase, a point on a "
            "cycle (think of a firefly that drifts about and flashes periodically).",
            "Every unit is attracted to every other unit. The attraction is multiplied by "
            "1 + J cos(phase difference): for positive J a unit is drawn more strongly to units that "
            "are in step with it, for negative J to units that are out of step.",
            "At short range units repel each other, so they never collapse onto one point.",
            "The phase of a unit is pulled towards the phases of the others when K is positive and "
            "pushed away from them when K is negative, and nearer units count for more (the pull falls "
            "off as one over the distance).",
            "All units are identical and nothing is random after the start: positions are drawn "
            "uniformly from a square of side 2 and phases uniformly from the whole cycle.",
            "The equations are integrated in steps of dt. Every unit interacts with every other, so "
            "doubling the number of units makes a run four times as long.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    kind = _kind(rule)
    if kind == "tipping":
        return [
            "The number of tipped nodes over time, and the control parameter of the start node, which "
            "climbs in steps until the start node tips.",
            "The cascade size: of the nodes that can be reached from the start node along the links, "
            "the share that tipped (the start node itself is not counted).",
            "Run an ensemble with a random start node: near the critical coupling strength the cascade "
            "size is close to 0 in some runs and close to 1 in others, with little in between.",
            "For every node its final state, the time at which it tipped, and whether it can be reached "
            "from the start node.",
            "A node whose push ends up only just above its tipping point moves so slowly that the run "
            "counts the system as settled and stops, leaving that node untipped. This is how the "
            "source's procedure works, and it makes cascades need a slightly stronger coupling than the "
            "tipping point alone suggests.",
        ]
    if kind in _QIF:
        out = [
            "The firing rate r of the population (spikes per cell per unit of time) and the mean "
            "membrane potential v.",
            "With the default settings the population starts in a state of low activity. The step of "
            "current switches it to high activity, with a burst and a ringing of the rate; when the "
            "current is removed it stays active. Both states exist for the same input.",
            "With the sine stimulus the population bursts once per cycle.",
        ]
        if kind == "qif-network":
            out += [
                "The rate is counted in a short sliding window, so it moves in small jumps, and with "
                "fewer cells both r and v are noisier. Compare with the variant 'rate-equations': the "
                "two agree better the more cells there are.",
                "For every cell its input, its number of spikes and its final potential (stored with a "
                "single run under 'events').",
            ]
        else:
            out.append("The peak rate and the averages over the second half of the run. Compare with the "
                       "main rule, which follows the individual cells.")
        return out
    if kind == "swarmalators":
        return [
            "S: how well the direction of a unit's position, seen from the origin, matches its phase. "
            "It is near 1 when the phases run once around the group like the colours of a colour "
            "wheel (a phase wave) and near 0 when there is no such order.",
            "The phase coherence: 1 when all units have the same phase, near 0 when the phases are "
            "spread evenly.",
            "The radius of the group and the mean speed of the units. A mean speed that falls to zero "
            "means the group has frozen into a static state.",
            "Together these tell the states apart: static sync (coherence 1), static async (both near "
            "0, no motion), static phase wave (S = 1, no motion), and the splintered and active phase "
            "waves (S between 0 and 1, units keep moving).",
            "The position and phase of every unit at the end.",
        ]
    return None


def _tipping_hints(p: dict[str, Any]) -> list[str]:
    a, b, x0, d = (float(p[k]) for k in ("a", "b", "x0", "coupling"))
    eps, step = float(p["rest_speed"]), float(p["ramp_step"])
    if not (a > 0 and b > 0 and step > 0):
        return []
    r_crit = closed.cusp_critical_control(a, b)
    reach = step * math.ceil((r_crit + eps) / step)
    upper = closed.cusp_resting_states(reach, a, b, x0)[-1]
    out = [f"An uncoupled node tips when its control parameter passes r_crit = {r_crit:.4g}. The start "
           f"node tips when its control parameter reaches {reach:.4g} and then rests at x = {upper:.4g}."]
    if d > 0:
        push = d * upper
        need = math.ceil((r_crit + eps) / push)
        out.append(f"A tipped node adds about {push:.3g} to each node it points to. A node needs more "
                   f"than {r_crit + eps:.4g} to follow within this procedure, so about {need} tipped "
                   "in-neighbour" + ("s are" if need != 1 else " is") + " needed, a little fewer where "
                   "untipped neighbours have already been pushed up. For a single link the critical "
                   f"coupling strength is {(r_crit + eps) / upper:.4g}.")
    else:
        out.append("With no coupling only the start node ever tips.")
    return out


def _qif_hints(p: dict[str, Any]) -> list[str]:
    eta, j, delta = float(p["eta_mean"]), float(p["coupling"]), float(p["delta"])
    if delta <= 0:
        return []

    def describe(points: list[tuple[float, float, str]]) -> str:
        return "; ".join(f"r = {r:.3g}, v = {v:.3g} ({kind})" for r, v, kind in points
                         if kind != "saddle")

    points = closed.qif_fixed_points(eta, j, delta)
    out = []
    if len(points) == 3:
        out.append("Without stimulus the rate equations have two stable states: " + describe(points)
                   + ". Which one is reached depends on where the run starts.")
    else:
        out.append("Without stimulus the rate equations have one stable state: " + describe(points) + ".")
    if p["stimulus"] == "step":
        during = closed.qif_fixed_points(eta + float(p["stimulus_amplitude"]), j, delta)
        out.append(f"While the step is on (η̄ + I₀ = {eta + float(p['stimulus_amplitude']):.3g}) the stable "
                   "state" + (" is " if len(during) < 3 else "s are ") + describe(during) + ".")
    if j > 0:
        out.append(f"A stable state approached by damped oscillations exists for η̄ above "
                   f"{closed.qif_focus_boundary(j, delta):.3g} (the source's Fig. 1).")
    return out


def _swarm_hints(p: dict[str, Any]) -> list[str]:
    j, k = float(p["J"]), float(p["K"])
    if not -1.0 <= j <= 1.0:
        return []
    if k > 0:
        state = "static sync: the units freeze in a disc, all with the same phase"
    elif k == 0 and j > 0:
        state = ("static phase wave: the units freeze in a ring, with the phase of each equal to the "
                 "direction of its position")
    elif k == 0:
        return []  # K = 0 with J <= 0 is not on the source's phase diagram
    elif j <= 0 or k < -1.2 * j:
        state = "static async: the units freeze in a disc with every phase present everywhere"
    else:
        state = ("a phase wave that keeps moving: splintered into clusters for K just below 0, with "
                 "units circulating around the ring (active phase wave) for more negative K; the "
                 "source runs these states for 1000 time units")
    out = [f"For these couplings the source's phase diagram (its Fig. 1, unit attraction) gives {state}. "
           "The boundary of the static async state, K ≈ −1.2 J, is the source's approximation."]
    if p["attraction"] == "linear":
        if k > 0:
            out.append(f"With linear attraction the disc has radius (1 + J)^(-1/2) = "
                       f"{closed.swarmalator_disc_radius(j, 'sync'):.4g} (the source's Eq. 7).")
        elif k == 0 and j > 0:
            r1, r2 = closed.swarmalator_phase_wave_radii(j)
            out.append(f"With linear attraction the ring lies between the radii {r1:.4g} and {r2:.4g} "
                       "(the source's Eqs. 10-11).")
        elif j <= 0 or k < -1.2 * j:
            out.append("With linear attraction the disc has radius 1 (the source's Eq. 8).")
        out.append("The phase diagram was drawn for the unit attraction; with linear attraction the "
                   "source reports further moving states.")
    return out


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Statements about the chosen parameters from the closed forms of the sources."""
    kind = _kind(spec.rule)
    if kind == "tipping":
        return _tipping_hints(p)
    if kind in _QIF:
        return _qif_hints(p)
    if kind == "swarmalators":
        return _swarm_hints(p)
    return []
