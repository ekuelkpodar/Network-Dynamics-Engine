"""Explanations for the pulse-coupled oscillators (PM-062), the network of
integrate-and-fire neurons (PM-071) and the balanced network of two-state
units (PM-219).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

import math
from typing import Any

from . import analytic
from .spec import ModelSpec, OdeRule

_KINDS = ("pulse-coupled", "balanced-binary", "lif-network")


def _kind(rule: Any) -> str:
    if isinstance(rule, OdeRule) and rule.system in _KINDS:
        return str(rule.system)
    return ""


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    kind = _kind(rule)
    if kind == "pulse-coupled":
        return [
            "Every oscillator has a state x between 0 and 1. It rises along a fixed curve that is "
            "steep at first and flattens towards the top, the same for all oscillators.",
            "When the state of an oscillator reaches 1 it fires and drops back to 0. At that moment "
            "the state of every other oscillator is raised by the pulse strength ε, or to 1 if it "
            "was closer to 1 than ε.",
            "An oscillator that a pulse has raised to 1 does not fire at that moment: it drops to 0 "
            "together with the one that fired, and from then on the two are one group that always "
            "fires together. A group of m oscillators pulls the others up by m·ε.",
            "Because the curve flattens, a pulse of the same size moves an oscillator further "
            "ahead in its cycle when it arrives late in the cycle. This is what pulls the "
            "oscillators together; with a straight line as the curve they would never come closer.",
            "Groups can only grow. The source proves that for almost every start all oscillators "
            "end up in one group, firing in unison.",
            "There is no network: every oscillator is coupled to all the others. Nothing is random "
            "after the start. The run has no natural end and needs a time limit; once all "
            "oscillators fire together nothing changes any more.",
        ]
    if kind == "balanced-binary":
        return [
            "Every unit is either active (1) or quiescent (0). There are excitatory and inhibitory "
            "units, and units outside the network that are active at a fixed level m₀.",
            "The wiring is drawn at random: a unit sends to any other unit with a probability such "
            "that every unit receives K inputs from each population on average. A connection from "
            "an excitatory unit adds to the input of the receiver while the sender is active, one "
            "from an inhibitory unit subtracts. The outside units add the constant amount K·J·m₀.",
            "Every unit has a threshold of the order of √K: the connections are strong, about √K "
            "active excitatory inputs are enough to cross it. The thresholds differ a little from "
            "unit to unit.",
            "At every step one unit is picked at random. It becomes active if its input at that "
            "moment exceeds its threshold, and quiescent otherwise. Excitatory units are picked "
            "once per unit of time each on average, inhibitory units once per τ.",
            "The excitatory and the inhibitory inputs of a unit are each of the order of K, far "
            "above the threshold. The activities of the two populations settle where the two nearly "
            "cancel; the small remainder and its fluctuations are of the order of the threshold, "
            "and the units switch on and off irregularly.",
            "There is no network to give: the wiring is part of the model. All units start "
            "quiescent. The run has no natural end and needs a time limit.",
        ]
    if kind == "lif-network":
        return [
            "Every neuron has a membrane potential V, in millivolts, that decays towards 0 with the "
            "time constant τ.",
            "A pulse from an excitatory neuron raises V by J at once; a pulse from an inhibitory "
            "neuron lowers it by g·J. A pulse arrives a fixed delay D after the spike that caused it.",
            "When V reaches the threshold θ the neuron fires a spike. For the refractory time τ_rp "
            "it ignores all pulses, and then it restarts from the reset potential V_r.",
            "Every neuron receives pulses from exactly C_E excitatory and C_I inhibitory neurons of "
            "the network, chosen at random, and from C_E synapses from outside, each of which "
            "delivers excitatory pulses at random times with the rate ν_ext.",
            "With four times fewer inhibitory than excitatory inputs, the two balance at g = 4. "
            "Below, excitation wins and the neurons fire fast, regularly and in step. Above, "
            "inhibition wins: the neurons fire irregularly at low rates, and the overall rate is "
            "steady, or oscillates fast (strong outside input) or slowly (outside input near the "
            "level that just reaches the threshold).",
            "There is no network to give: the wiring is part of the model and is drawn afresh for "
            "every run. Between pulses the potential is known exactly, so the run follows the "
            "equations pulse by pulse without a time step. All neurons start at rest. The run has "
            "no natural end and needs a time limit, in milliseconds.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not one of this module's."""
    kind = _kind(rule)
    if kind == "pulse-coupled":
        return [
            "groups: the number of groups of oscillators that fire at different moments. It starts "
            "at the number of oscillators, can only fall, and is 1 when all fire together.",
            "largest_group: the share of the oscillators in the largest group.",
            "fired: the number of oscillators that fired since the previous row. With a time limit "
            "of 20 cycles a row covers a tenth of a cycle, as in the source's Fig. 5: the spikes of "
            "this curve grow as the groups grow.",
            "synchronized_at and synchronized_after_periods (in the summary): when the last two "
            "groups merged, in time and in cycles; period: the length of one cycle.",
            "A single run also stores the phase, state and group of every oscillator at the end.",
        ]
    if kind == "balanced-binary":
        return [
            "activity_excitatory and activity_inhibitory: the share of active units in each "
            "population at the time of the row. In the balanced state they rise in proportion to "
            "the outside activity m₀.",
            "input_excitatory and input_inhibitory: the mean total input of a unit of each "
            "population, in units of the lowest threshold of that population. It stays near 1 "
            "although its excitatory and inhibitory parts are many times larger.",
            "late_activity_excitatory and late_activity_inhibitory (in the summary): the activities "
            "averaged over the rows of the second half of the run.",
            "A single run also stores, for every unit, its kind, threshold, state, input and the "
            "share of the run it was active; the shares differ widely between units.",
        ]
    if kind == "lif-network":
        return [
            "rate_excitatory and rate_inhibitory: spikes per neuron per second (Hz) of the two kinds "
            "of neurons, over the time since the previous row. A steady curve is the asynchronous "
            "state; regular swings are a rhythm of the whole network.",
            "mean_potential: the mean membrane potential in mV at the time of the row (a refractory "
            "neuron counted at the reset potential).",
            "mean_rate_excitatory, mean_rate_inhibitory, mean_rate (in the summary): the rates over "
            "the whole run; cv_interval: the standard deviation of the intervals between the spikes "
            "of a neuron divided by their mean, averaged over the neurons. Near 0: regular firing; "
            "near 1 or above: irregular, like a random process.",
            "A single run also stores the number of spikes and the rate of every neuron and the "
            "list of spikes (time and neuron, the first million), from which a raster plot and the "
            "overall rate in short bins can be drawn.",
            "A row covers 1/200 of the time limit. To see a rhythm of 180 Hz the rows must be "
            "shorter than about 2 ms: a time limit of 400 ms or less.",
        ]
    return None


def _pulse_hints(p: dict[str, Any]) -> list[str]:
    n, eps, kind = int(float(p["oscillators"])), float(p["pulse"]), str(p["rise"])
    out = []
    if kind == "leaky":
        period = analytic.pulse_coupled_period(float(p["drive"]), float(p["leak"]))
        out.append(f"One cycle lasts T = ln(S₀/(S₀ − γ))/γ = {period:.4g} (the source, Section 2.1). "
                   f"A time limit of {20 * period:.4g} is 20 cycles.")
    else:
        b = float(p["dissipation"])
        out.append("One cycle lasts 1 with the logarithmic curve.")
        if 0 < eps < 1:
            out.append(f"Two oscillators stay apart only at the phase difference φ* = "
                       f"{analytic.pulse_coupled_fixed_point(b, eps):.4f} (the source's Eq. 2.17); "
                       f"every return multiplies the distance from it by e^(2bε) = "
                       f"{math.exp(2 * b * eps):.3g} (Eq. 2.10).")
    if eps == 0:
        out.append("ε = 0: the oscillators do not feel each other and never synchronize.")
    else:
        out.append(f"A group of {math.ceil(1 / eps)} oscillators or more pulls every other oscillator "
                   "to the threshold at once (m·ε ≥ 1).")
        if n * eps > 3:
            out.append(f"With N·ε = {n * eps:g} the pulses are strong: starting from random states, "
                       "the oscillators merge within a fraction of a cycle. The source's Fig. 5 "
                       "(N = 100, ε = 0.3 as printed) takes about 9 cycles; in our runs the printed "
                       "values take 0.1 to 0.6 cycles, and a pulse of ε/N = 0.003 takes 8 to 23.")
    out.append("The run needs a time limit.")
    return out


def _binary_hints(p: dict[str, Any]) -> list[str]:
    k, m0, spread = float(p["k_inputs"]), float(p["external_activity"]), float(p["threshold_spread"])
    strengths = (float(p["j_e0"]), float(p["j_i0"]), float(p["j_ee"]), float(p["j_ie"]), float(p["j_ei"]),
                 float(p["j_ii"]))
    theta_e, theta_i = float(p["theta_e"]), float(p["theta_i"])
    ne, ni = float(p["n_excitatory"]), float(p["n_inhibitory"])
    out = []
    try:
        lead = analytic.balanced_linear_rates(m0, k, *strengths, theta_e + 0.5 * spread, theta_i + 0.5 * spread)
        out.append(f"Balance to leading order (the source's Eq. 3, with the mean thresholds): "
                   f"m_E = {lead[0]:.4f}, m_I = {lead[1]:.4f}.")
    except ValueError:
        out.append("J_EE·J_II = J_EI·J_IE: the balance equations (the source's Eq. 3) have no solution.")
    full = analytic.balanced_gaussian_rates(m0, k, *strengths, theta_e, theta_i, spread)
    if full[0] > 0:
        out.append(f"With the fluctuations of the input at this K (Gaussian input with the mean and "
                   f"variance of the source's Eqs. 1-2; our own algebra): m_E = {full[0]:.4f}, "
                   f"m_I = {full[1]:.4f}. A network of finite size comes out a few per cent lower.")
    drive = k * strengths[0] * m0
    if drive <= theta_e * math.sqrt(k):
        out.append(f"The outside input to an excitatory unit, K·J_E0·m₀ = {drive:.4g}, is below the "
                   f"lowest threshold θ_E·√K = {theta_e * math.sqrt(k):.4g}: from the quiescent start "
                   "no excitatory unit can turn on.")
    out.append(f"A unit sends to another with probability {k / ne:.3g} (excitatory) or {k / ni:.3g} "
               f"(inhibitory); the wiring has about {2 * k * (ne + ni):.3g} links. The source asks "
               "for K much smaller than the population sizes.")
    out.append("The run needs a time limit; the source's Fig. 2A shows 100 units of time.")
    return out


def _lif_hints(p: dict[str, Any]) -> list[str]:
    ne, ni, eps = float(p["n_excitatory"]), float(p["n_inhibitory"]), float(p["connection_probability"])
    ce, ci = round(eps * ne), round(eps * ni)
    if ce < 1:
        return []
    j, g, ratio = float(p["psp_amplitude"]), float(p["relative_inhibition"]), float(p["external_rate_ratio"])
    tau, theta = float(p["membrane_time"]), float(p["threshold"])
    reset, refractory = float(p["reset_potential"]), float(p["refractory_time"])
    gamma = ci / ce
    nu_thr = analytic.brunel_threshold_rate(j, ce, tau, theta)
    out = [f"Every neuron receives C_E = {ce} excitatory and C_I = {ci} inhibitory connections and "
           f"{ce} outside synapses. ν_thr = θ/(J·C_E·τ) = {nu_thr:.4g} Hz, so each outside synapse "
           f"fires at {ratio * nu_thr:.4g} Hz."]
    if g * gamma < 1:
        out.append(f"g·C_I/C_E = {g * gamma:.3g} is below 1: excitation dominates. The source finds "
                   "fast, regular firing in step near the saturation rate 1/τ_rp.")
    elif g * gamma > 1:
        out.append(f"g·C_I/C_E = {g * gamma:.3g} is above 1: inhibition dominates. The source finds "
                   "irregular firing at low rates; the overall rate is steady for moderate outside "
                   "input and oscillates for strong input or input near ν_thr (its Figs. 2 and 7).")
    else:
        out.append("g·C_I/C_E = 1: excitation and inhibition balance exactly on average.")
    rates = analytic.brunel_stationary_rates(g, ratio, j, ce, gamma, tau, theta, reset, refractory)
    if rates:
        listed = ", ".join(f"{r:.3g}" for r in rates)
        out.append(f"Stationary rate from the source's Eqs. 20-21: {listed} Hz"
                   + (" (three states: almost quiescent, unstable, active)." if len(rates) == 3 else "."))
    else:
        out.append("The source's Eqs. 20-21 give no stationary rate above 0.001 Hz: an almost "
                   "quiescent network.")
    if eps > 0.15:
        out.append(f"The connection probability {eps:g} is high. The source's theory is for sparse "
                   "wiring (a connection probability much below 1).")
    out.append(f"The wiring has {int((ne + ni) * (ce + ci))} connections. The source's network "
               "(12 500 neurons) takes 20 to 35 seconds of computing per second of model time.")
    out.append("The run needs a time limit in milliseconds.")
    return out


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the sources' formulas say about the chosen parameters."""
    kind = _kind(spec.rule)
    try:
        if kind == "pulse-coupled":
            return _pulse_hints(p)
        if kind == "balanced-binary":
            return _binary_hints(p)
        if kind == "lif-network":
            return _lif_hints(p)
    except (ValueError, TypeError, KeyError, ZeroDivisionError):
        return []
    return []
