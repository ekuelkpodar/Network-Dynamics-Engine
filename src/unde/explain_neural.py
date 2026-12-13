"""Explanations for three models of nerve and muscle activity run by engine E4:
Wilson-Cowan (PM-072), Morris-Lecar (PM-187) and Hodgkin-Huxley (PM-069).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

import math
from typing import Any

from . import analytic
from .spec import ModelSpec, OdeRule

_SYSTEMS = ("wilson-cowan", "morris-lecar", "hodgkin-huxley")
_END = ("There is no network and no randomness: the same settings always give the same curves. "
        "The equations are integrated numerically to high accuracy up to the time limit you set. "
        "Time is in milliseconds.")


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def _system(rule: Any) -> str | None:
    return rule.system if isinstance(rule, OdeRule) and rule.system in _SYSTEMS else None


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    system = _system(rule)
    if system == "wilson-cowan":
        s = {n: _sym(spec, n) for n in ("c1", "c2", "c3", "c4", "P", "Q", "a_e", "theta_e", "r_e",
                                        "tau_e", "tau_i")}
        return [
            "The model follows one small region of nerve tissue as two groups of cells: excitatory "
            "cells, which push other cells towards firing, and inhibitory cells, which hold them back. "
            "E and I are the activities of the two groups: the proportion of their cells firing per "
            "unit time, measured from a low resting level, so that E = I = 0 is rest.",
            f"The excitatory cells receive an input {s['c1']} × E − {s['c2']} × I + {s['P']}: they "
            f"excite each other, the inhibitory cells restrain them, and {s['P']} comes from outside. "
            f"The inhibitory cells receive {s['c3']} × E − {s['c4']} × I + {s['Q']}.",
            "A response curve turns each input into the share of the group that it would make fire. "
            "The curve is S-shaped: little happens below a threshold, and above it the group saturates. "
            f"{s['theta_e']} sets where the excitatory curve is steepest and {s['a_e']} how steep it is; "
            "the inhibitory cells have their own two values.",
            f"A cell that has just fired cannot fire again for a time {s['r_e']} (the refractory "
            "period), so the more active a group already is, the fewer of its cells are left to respond.",
            f"Each activity moves towards the value its input calls for, with time constant {s['tau_e']} "
            f"for the excitatory and {s['tau_i']} for the inhibitory cells.",
            "The run starts at rest unless you give starting activities. The outside inputs stay "
            "constant during the run.",
            _END,
        ]
    if system == "morris-lecar":
        s = {n: _sym(spec, n) for n in ("current", "g_L", "g_Ca", "g_K", "V_L", "V_Ca", "V_K", "C",
                                        "lambda_N", "V1", "V3")}
        return [
            "The model follows the voltage V across one patch of muscle membrane, the same everywhere "
            "on the patch.",
            "Current crosses the membrane by three routes. Calcium channels pull the voltage up towards "
            f"{s['V_Ca']}; potassium channels pull it down towards {s['V_K']}; a constant leak pulls it "
            f"towards {s['V_L']}. Each route carries a current equal to its conductance times the "
            "distance of the voltage from the value it pulls towards.",
            "M is the fraction of calcium channels that are open and N the fraction of potassium "
            "channels. Both kinds open as the voltage rises, along an S-shaped curve, half of them "
            f"being open at {s['V1']} (calcium) and {s['V3']} (potassium). Neither kind closes again "
            "by itself while the voltage stays high.",
            f"The potassium channels follow the voltage with a delay set by {s['lambda_N']}. The "
            "calcium channels are much faster: by default they are taken to follow the voltage "
            "at once (two equations); they can also be followed in time (three equations).",
            f"The voltage changes at a rate equal to the applied current {s['current']} minus the "
            f"three currents, divided by the capacitance {s['C']}.",
            "Calcium opening first drives the voltage up; potassium opening later brings it down. "
            "When the two are in balance the voltage oscillates; when one dominates it settles on a "
            "high or a low plateau.",
            "The run starts at the starting potential you set, with the channels at their steady "
            "state for that potential, unless you give starting values. " + _END,
        ]
    if system == "hodgkin-huxley":
        s = {n: _sym(spec, n) for n in ("initial_depolarisation", "V_Na", "V_K", "V_l", "g_Na", "g_K",
                                        "C_M", "current", "temperature")}
        return [
            "The model follows the voltage across the membrane of a nerve fibre, the same along the "
            "whole fibre. V is the voltage measured from its resting value. As in the source, a "
            "negative V is a depolarisation; the charts show the depolarisation, −V, so that an "
            "action potential points upwards.",
            "Current crosses the membrane by three routes: sodium channels, which pull V towards "
            f"{s['V_Na']} (a large depolarisation); potassium channels, which pull it towards "
            f"{s['V_K']} (slightly beyond rest); and a small constant leak towards {s['V_l']}.",
            f"The sodium conductance is {s['g_Na']} × m³ × h and the potassium conductance "
            f"{s['g_K']} × n⁴. m, h and n are numbers between 0 and 1. On depolarisation m rises "
            "quickly (sodium channels open), h falls more slowly (they shut again: inactivation) and n "
            "rises slowly (potassium channels open).",
            "Each of m, h and n moves towards a steady value that depends on the voltage, at a rate "
            f"that also depends on the voltage and on the temperature {s['temperature']}: three times "
            "faster for every 10 °C.",
            f"V changes at a rate equal to the applied current {s['current']} minus the three ionic "
            f"currents, divided by the capacity {s['C_M']}.",
            f"The run starts just after a short shock that has depolarised the membrane by "
            f"{s['initial_depolarisation']}, with m, h and n still at their resting values. A shock "
            "above the threshold sets off an action potential: sodium rushes in and drives the "
            "depolarisation to about 100 mV, then inactivation and potassium bring it back, a little "
            "beyond rest, within a few milliseconds.",
            _END,
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, in words, or ``None`` if the rule is not one of this module's."""
    system = _system(rule)
    if system == "wilson-cowan":
        return [
            "E and I over time: the activities of the excitatory and the inhibitory cells.",
            "E − I, which the source relates to the electrical signal an electrode near the cells "
            "would pick up.",
            "Whether the activities settle or keep oscillating: the size of the last swing of E "
            "(from a low point to the next high point) is 0 when they have settled.",
            "For an oscillation: its period, the time between the last two high points of E, and the "
            "average of E over that time.",
            "Repeat with a different outside input P: the oscillation exists only between a lowest and "
            "a highest input, and it gets faster as the input grows. With other connection strengths "
            "the same input can instead leave the cells either at rest or highly active, depending "
            "on where they start.",
        ]
    if system == "morris-lecar":
        return [
            "V over time: the membrane voltage.",
            "M and N over time: the fractions of calcium and of potassium channels that are open.",
            "Whether the voltage settles or keeps oscillating: the size of the last swing of V (from a "
            "low point to the next high point) is 0 when it has settled.",
            "For an oscillation: its period, the time between the last two high points of V, and the "
            "average of V over that time.",
            "Repeat with a different current: oscillations exist only in a middle range; below it the "
            "voltage rests low, above it it settles high.",
        ]
    if system == "hodgkin-huxley":
        return [
            "The depolarisation −V over time: an action potential is a rise of about 100 mV lasting "
            "a few milliseconds, followed by a dip below rest (the positive phase).",
            "m, h and n over time, and the total conductance of the membrane, which rises many times "
            "over during an action potential.",
            "Spike height: the largest depolarisation reached, and when. After a shock too weak to set "
            "off an action potential it is just the size of the shock.",
            "The largest conductance, the fastest rise of the depolarisation, and the depth of the dip "
            "below rest after the peak.",
            "Repeat with a smaller shock: below a threshold of a few millivolts no action potential "
            "follows, above it the height hardly depends on the shock.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the source's own analysis says about the chosen parameters."""
    system = _system(spec.rule)
    out: list[str] = []
    if system == "wilson-cowan":
        f = {k: float(p[k]) for k in ("c1", "c2", "c3", "c4", "a_e", "theta_e", "a_i", "theta_i", "P",
                                      "Q", "r_e", "r_i", "tau_e", "tau_i")}
        if f["c3"] > 0:
            states = analytic.wilson_cowan_steady_states(**f)
            stable = [s for s in states if s["stable"]]
            listed = ", ".join(f"E = {s['E']:.3g}" for s in stable)
            if len(states) == 1 and not stable:
                out.append(f"With these inputs there is a single steady state (E = {states[0]['E']:.3g}, "
                           f"I = {states[0]['I']:.3g}) and it is unstable: the activities oscillate "
                           "for ever (a limit cycle).")
            elif len(stable) == 1:
                out.append(f"With these inputs the activities have one stable steady state, at {listed}"
                           + ("." if len(states) == 1 else f", out of {len(states)} steady states."))
            elif stable:
                out.append(f"With these inputs there are {len(stable)} stable steady states ({listed}): "
                           "where the activities end up depends on where they start, and a slowly "
                           "changing input traces a hysteresis loop.")
        if f["r_e"] == 1.0 and f["r_i"] == 1.0 and f["c2"] > 0 and f["c3"] > 0:
            c = analytic.wilson_cowan_conditions(f["c1"], f["c2"], f["c3"], f["c4"], f["a_e"], f["a_i"])
            if not c["eq17"]:
                out.append("c₁ is at most 9/aₑ: the source's sufficient condition (17) for several "
                           "steady states is not met.")
            elif c["eq18"] and c["eq22"]:
                out.append("The connection strengths meet the source's requirements (21) and (22): for "
                           "some inputs there is a single steady state near the thresholds. It is "
                           "unstable, giving a limit cycle, if the excitatory cells excite each other "
                           "strongly enough; condition (20) is sufficient for that"
                           + (" and is met." if c["eq20"] else " but is not met, which decides nothing."))
            elif c["eq18"]:
                out.append("The connection strengths meet the source's condition (18): for some inputs "
                           "there are five steady states"
                           + ("." if c["eq20"] else ", and several of them can be stable at once "
                                                    "(multiple hysteresis, Theorem 3)."))
            else:
                out.append("The connection strengths meet the source's condition (17): for some inputs "
                           "there are three steady states, two of them stable (simple hysteresis).")
    if system == "morris-lecar":
        f = {k: float(p[k]) for k in ("current", "g_L", "g_Ca", "g_K", "V_L", "V_Ca", "V_K", "lambda_N",
                                      "V1", "V2", "V3", "V4", "C")}
        full = p["calcium_activation"] == "dynamic"
        points = analytic.morris_lecar_singular_points(**f)
        tail = (" This is for calcium channels that follow the voltage at once; followed in time, they "
                "can change whether a resting state is stable." if full else "")
        if len(points) == 1:
            ev = points[0]["eigenvalues"]
            v = points[0]["V"]
            if ev.real.max() > 0:
                out.append(f"There is one resting voltage, {v:.3g} mV, and it is unstable: the voltage "
                           "oscillates for ever (a limit cycle)." + tail)
            elif abs(ev.imag).max() > 0:
                out.append(f"There is one resting voltage, {v:.3g} mV. It is stable and is approached "
                           f"through oscillations that die away, with a period near "
                           f"{2 * math.pi / abs(ev.imag).max():.3g} msec." + tail)
            else:
                out.append(f"There is one resting voltage, {v:.3g} mV. It is stable and is approached "
                           "without oscillation." + tail)
        elif points:
            settled = [f"{q['V']:.3g} mV" for q in points if q["eigenvalues"].real.max() < 0]
            out.append(f"There are {len(points)} resting voltages, of which {len(settled)} are stable"
                       + (f" ({', '.join(settled)})" if settled else "")
                       + ": where the voltage ends up can depend on where it starts." + tail)
    if system == "hodgkin-huxley":
        rest = analytic.hodgkin_huxley_steady_gates(0.0)
        out.append(f"At rest m = {rest['m']:.3g}, h = {rest['h']:.3g} and n = {rest['n']:.3g}. With the "
                   "source's constants at 6.3 °C, a shock of 6 mV dies away and one of 7 mV sets off an "
                   "action potential (its Fig. 12); other constants move that threshold.")
    return out
