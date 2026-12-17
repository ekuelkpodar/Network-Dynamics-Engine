"""Explanations for the repressilator (PM-068) and the synfire chain (PM-240).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

import math
from typing import Any

from . import analytic_circuits as closed
from .spec import ModelSpec, OdeRule


def _system(rule: Any) -> str:
    return rule.system if isinstance(rule, OdeRule) else ""


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if _system(rule) == "repressilator":
        return [
            "Three genes, lacI, tetR and cI, sit in a ring. The protein of each gene is a repressor "
            "of the next: LacI shuts down tetR, TetR shuts down cI, and CI shuts down lacI.",
            "Each gene is followed through two quantities: its mRNA and its protein. mRNA is made "
            "at a rate that falls with the level p of the gene's repressor as α/(1 + pⁿ) + α₀, and "
            "decays. Protein is made in proportion to the mRNA and decays β times as fast as the "
            "mRNA does.",
            "α is the strength of the promoter, α₀ its leakiness (what it still makes when fully "
            "repressed), n the Hill coefficient: the larger n, the more switch-like the repression.",
            "There is exactly one state in which nothing changes; in it the three genes have the "
            "same levels. If it is stable, the levels spiral into it. If it is unstable, the "
            "proteins rise and fall for ever, one after the other.",
            "The equations are solved to high accuracy; there is no randomness and no network. "
            "Time is counted in mRNA lifetimes, protein in units of K_M, the number of repressors "
            "that shuts a promoter down to half. The run needs a time limit (max_time): the "
            "equations have no natural end.",
        ]
    if _system(rule) == "synfire-chain":
        return [
            "Model neurons are arranged in groups, the groups in a row. Every neuron of a group "
            "sends its spikes to every neuron of the next group; there are no connections inside "
            "a group.",
            "A neuron sums its input on a leaky membrane. Each arriving spike makes a small, brief "
            "change of the potential (a fraction of a millivolt, peaking after about 2 ms): "
            "upwards from an excitatory synapse, downwards from an inhibitory one. When the "
            "potential reaches the threshold the neuron fires a spike, its potential is put back "
            "and held for the refractory time.",
            "Every neuron also receives a steady rain of spikes from thousands of background "
            "cells, excitatory and inhibitory, which keeps its potential fluctuating some way "
            "below the threshold and makes it fire now and then on its own.",
            "At the start a pulse packet is given to the first group: a spikes, their times spread "
            "with standard deviation σ. If enough neurons of the group fire close together, their "
            "spikes form the packet for the next group, a delay later, and so on down the chain.",
            "From group to group a volley either becomes fuller and sharper, until almost every "
            "neuron fires within a fraction of a millisecond, or thinner and more spread out, "
            "until it is lost in the background. Few or widely spread spikes die; many or tight "
            "ones survive; smaller groups need tighter and fuller volleys, and below a certain "
            "group size nothing survives.",
            "Time advances in small steps (0.1 ms) and spike times lie on that grid. Each run is "
            "one realisation of the background input, so near the border the outcome varies from "
            "run to run. The run needs a time limit (max_time), in milliseconds: allow about 7 ms "
            "per group after the packet. A very long run ends early with the reason size-limit.",
            "Not in this model: the source's neuron is also harder to excite for 15 ms after a "
            "spike, by a mechanism the source does not specify.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not this module's."""
    if _system(rule) == "repressilator":
        return [
            "m_lacI, m_tetR, m_cI: the mRNA levels of the three genes.",
            "p_lacI, p_tetR, p_cI: the protein levels, in units of K_M. In an oscillation they "
            "peak one after the other, a third of a period apart.",
            "period (in the summary): time between successive maxima of the first protein, in "
            "mRNA lifetimes, averaged over the last three; 0 if there were fewer than two maxima.",
            "last_peak_p_lacI and last_trough_p_lacI: the last maximum and minimum of the first "
            "protein. They approach each other when the levels spiral into the steady state and "
            "stay apart in a sustained oscillation.",
        ]
    if _system(rule) == "synfire-chain":
        return [
            "spikes: number of spikes in the whole network since the previous recorded time. A "
            "travelling volley shows as a burst every time it passes a group.",
            "mean_potential: the membrane potential averaged over all neurons, in millivolts.",
            "front_group: the furthest group that has fired a volley holding at least half its "
            "neurons (0 before any has). It climbs one group per delay while the volley travels "
            "and stops where the volley dies.",
            "In the summary: propagated (1 if the last group fired a volley holding at least half its "
            "neurons), last_volley_spikes "
            "and last_volley_dispersion (the volley of the last group: number of spikes, and half "
            "the spread between the 16th and 84th percentile of their times, in ms), firing_rate "
            "(spikes per neuron per second over the run, volleys included).",
            "Stored with a single run: the volley of every group (spikes, time, dispersion) and "
            "the time and neuron of every spike, from which a raster can be drawn.",
        ]
    return None


def _repressilator_hints(p: dict[str, Any]) -> list[str]:
    alpha, alpha0, beta, hill = (float(p[k]) for k in ("alpha", "alpha0", "beta", "hill"))
    level = closed.repressilator_steady_state(alpha, alpha0, hill)
    x = closed.repressilator_feedback(alpha, alpha0, hill)
    out = [f"Steady state: every protein and mRNA level at {level:.4g} (the solution of "
           f"p = α/(1 + pⁿ) + α₀, the source's Box 1). The slope of repression there is X = {x:.4g}."]
    if closed.repressilator_unstable(alpha, alpha0, beta, hill):
        why = ("X is at or below −2, where the state is unstable for every β" if x <= -2 else
               f"(β+1)²/β = {(beta + 1) ** 2 / beta:.4g} is below 3X²/(4+2X) = {3 * x * x / (4 + 2 * x):.4g}")
        out.append(f"The steady state is unstable ({why}; Box 1): the proteins oscillate for ever, "
                   "unless the three genes start with exactly equal levels.")
    else:
        out.append(f"The steady state is stable ((β+1)²/β = {(beta + 1) ** 2 / beta:.4g} is not below "
                   f"3X²/(4+2X) = {3 * x * x / (4 + 2 * x):.4g}; Box 1): the levels settle on it, "
                   "possibly after some damped swings.")
    omega = closed.repressilator_hopf_frequency(alpha, alpha0, beta, hill)
    if omega == omega and omega > 0:
        out.append(f"At the border between the two regimes the oscillation would have the period "
                   f"{2 * math.pi / omega:.4g} mRNA lifetimes (2π/√(β(1 + X/2)), from the same "
                   "linear analysis); well inside the unstable regime the period is longer.")
    return out


def _synfire_hints(p: dict[str, Any]) -> list[str]:
    tau = float(p["membrane_time"])
    tau_a = closed.alpha_psp_time_constant(tau, float(p["psp_time_to_peak"]))
    amplitude = float(p["psp_amplitude"])
    gap = float(p["threshold"]) - float(p["resting_potential"])
    rate_e = float(p["excitatory_synapses"]) * float(p["excitatory_rate"]) / 1000.0
    rate_i = float(p["inhibitory_synapses"]) * float(p["inhibitory_rate"]) / 1000.0
    mean, sd = closed.shot_noise_mean_sd(amplitude, tau, tau_a, rate_e, rate_i)
    out = [f"One spike changes the potential by {amplitude:.3g} mV at its peak; the change stays "
           f"above half its height for {closed.alpha_psp_half_width(tau, tau_a):.3g} ms (the "
           f"alpha-function current has the time constant {tau_a:.3g} ms).",
           f"Background input alone holds a neuron that never fires at {mean:.3g} mV above rest on "
           f"average, with a standard deviation of {sd:.3g} mV (Campbell's theorem); the threshold "
           f"is {gap:.3g} mV above rest."]
    if amplitude > 0:
        need = (gap - mean) / amplitude
        if need > 0:
            out.append(f"It takes about {need:.0f} simultaneous spikes to lift the average neuron "
                       "from its mean potential to the threshold; the background fluctuations "
                       "bring some neurons there with fewer. The source: the smallest group that "
                       "can carry a volley is set by this ratio.")
        else:
            out.append("The mean potential under background input is at or above the threshold: "
                       "the neurons fire continuously and no volley stands out.")
    w, a = float(p["group_size"]), float(p["packet_spikes"])
    if a > w:
        out.append("The packet has more spikes than a group has neurons; later volleys cannot "
                   "be that large.")
    out.append("The source's own figures for groups of 100 (its neuron is less excitable than "
               "this one): a synchronous packet needs about 50 spikes to survive, the stable "
               "volley has about 95 spikes with a dispersion of 0.5 ms, and groups below about 90 "
               "neurons carry nothing. Measured with this model: about 42 spikes, 101 spikes "
               "with 0.25 ms, and groups of about 80 to 85 (REGISTRY_ISSUES 19.E.3).")
    return out


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the sources' analysis says about the chosen parameters."""
    system = _system(spec.rule)
    try:
        if system == "repressilator":
            return _repressilator_hints(p)
        if system == "synfire-chain":
            return _synfire_hints(p)
    except (ValueError, TypeError, KeyError):
        return []
    return []
