"""Explanations for the Epileptor (PM-221) and for the integrodifference model
of an invading population (PM-323).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

import math
from typing import Any

from . import analytic
from .spec import IntegrodifferenceRule, ModelSpec, OdeRule

_SCALE = {"normal": "normal_b", "laplace": "laplace_b", "root-exponential": "root_alpha",
          "cauchy": "cauchy_beta"}


def _seizure(rule: Any) -> bool:
    return isinstance(rule, OdeRule) and rule.system == "epileptor"


def _invasion(rule: Any) -> bool:
    return isinstance(rule, IntegrodifferenceRule)


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if _seizure(rule):
        return [
            "There is no network: the model is one piece of tissue described by five numbers "
            "that change continuously in time.",
            "x1 and y1 form a fast pair. For some values of the slow variable z this pair sits "
            "at rest, for others it oscillates rapidly: these oscillations are the fast "
            "discharges of a seizure. For a range of z both are possible, and which one the "
            "pair is in depends on where it came from.",
            "z, the permittivity, changes about 3000 times more slowly: dz/dt = (4 (x1 − x0) − "
            "z) / τ0. While the tissue is at rest (x1 low) z falls, until the resting state "
            "disappears and the fast pair jumps into oscillation: the seizure begins. During "
            "the seizure (x1 high on average) z rises, until the oscillation disappears and "
            "the pair falls back to rest: the seizure ends. Then the cycle starts again.",
            "x2 and y2 form a second, slower pair that produces spikes and spike-and-wave "
            "events. It is pushed by a running average of x1 and held back by z; in turn x2 "
            "enters the equation of x1 during a seizure.",
            "The excitability x0 decides whether the cycle runs. Below a critical value "
            "(about −2.06 with the other values at their defaults) the resting state stays "
            "stable and z settles; above it seizures recur by themselves.",
            "White noise can be added to the two pairs (not to z). It produces spikes between "
            "seizures and makes seizures start earlier or later; runs with different seeds "
            "then differ. With both noise values at 0 there is no randomness at all.",
            "The equations have no end of their own: a run needs a time limit. Without noise "
            "they are integrated with an adaptive method to high accuracy; with noise, with a "
            "fixed step dt. A run starts from the source's initial values unless five values "
            "(x1, y1, z, x2, y2) are given.",
        ]
    if _invasion(rule):
        return [
            "There is no network: the population lives on a line, and what is followed is its "
            "density at every point of the line. Time advances in whole generations.",
            "Every generation has two parts. First the population grows where it is: the "
            "density N at a point becomes f(N). With the Beverton-Holt or the Ricker function "
            "a sparse population multiplies by R0 and a dense one levels off at the capacity "
            "K; 'linear' multiplies by R0 without limit; 'allee-step' gives K wherever the "
            "density is at least a threshold and nothing elsewhere (a population too sparse "
            "to reproduce).",
            "Then all offspring disperse: each moves a random distance, to the left or to the "
            "right with equal chance, drawn from the dispersal kernel. The new density at a "
            "point is the sum of what arrives there from everywhere.",
            "The four kernels differ in their tails. 'normal' has the thinnest tail, 'laplace' "
            "an exponential one. With both, the front of the invasion settles to a constant "
            "speed. 'root-exponential' and 'cauchy' have fat tails: a few offspring travel very "
            "far, found new populations ahead of the front, and the invasion keeps "
            "accelerating.",
            "The line is represented by evenly spaced grid points on a domain of fixed length, "
            "and the sum over arrivals is the trapezoidal rule over those points. Offspring "
            "that leave the domain are lost.",
            "The run starts from a point source at the origin, or from an interval around the "
            "origin filled to capacity. It ends at the step limit (12 generations unless "
            "another is given), when the population reaches an end of the domain, or when "
            "nothing is left.",
            "There is no randomness: the density is an average over all the random moves, and "
            "every run with the same values gives the same result.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not this module's."""
    if _seizure(rule):
        return [
            "x1, y1, z, x2, y2: the five variables at 201 evenly spaced times. That is enough "
            "to see seizures come and go, not the single discharges inside a seizure.",
            "x1_plus_x2: the sum the source compares with a recorded field potential. It sits "
            "at a low baseline between seizures and jumps to a higher level during one.",
            "z: falls slowly between seizures and rises during them; its turning points are "
            "the starts and ends of the seizures.",
            "x1_running_mean: x1 averaged over about 1/γ time units, the signal that the "
            "second pair receives. Seizures are counted from it: one begins when it rises "
            "above −0.5 and ends when it falls below −1 (this library's measure).",
            "In the summary: seizures, mean_seizure_length and "
            "mean_time_between_seizure_starts, counted from the recorded times after the first "
            "3/γ time units; critical_x0, the excitability above which seizures recur; and "
            "resting_x1, the resting value of x1 for the chosen x0.",
        ]
    if _invasion(rule):
        return [
            "extent: how far the population reaches from the origin, measured where the "
            "density first falls below the threshold (0.05 by default; the Allee threshold "
            "with 'allee-step').",
            "advance: the growth of the extent in the last generation, the speed of the "
            "invasion. It levels off for the 'normal' and 'laplace' kernels and keeps growing "
            "for the fat-tailed ones.",
            "total_population: the density summed over the line. peak_density: the highest "
            "density anywhere.",
            "In the summary: last_advance and last_acceleration (the change of the advance "
            "from one generation to the next: near zero for a wave of constant speed), and "
            "kernel_mass_on_grid, the kernel summed over the grid, which should be close to 1; "
            "if it is not, the grid is too coarse or the domain too short for the kernel.",
            "The density at every grid point at the end is stored with a single run.",
        ]
    return None


def _seizure_hints(p: dict[str, Any]) -> list[str]:
    x0 = float(p["x0"])
    critical = analytic.epileptor_critical_excitability(float(p["y0"]), float(p["i_rest1"]))
    if x0 > critical:
        out = [f"x0 = {x0:.4g} is above the critical excitability {critical:.4g}: the resting "
               "state is unstable and seizures recur by themselves (with the default values "
               "about every 1900 time units without noise; noise shortens the cycle)."]
    else:
        rest = analytic.epileptor_resting_state(x0, float(p["y0"]), float(p["i_rest1"]))
        out = [f"x0 = {x0:.4g} is not above the critical excitability {critical:.4g}: the "
               f"tissue settles at rest (x1 = {rest[0]:.3g}, z = {rest[2]:.3g}); the run starts "
               "inside a seizure, which ends and is not followed by another unless noise "
               "sets one off."]
    out.append("The critical value is this library's calculation from the source's equations, "
               "exact when z is infinitely slow.")
    if float(p["noise1"]) > 0 or float(p["noise2"]) > 0:
        out.append(f"With noise the equations are integrated with the fixed step dt = "
                   f"{float(p['dt']):.3g}; a run takes at most 20 million steps.")
    return out


def _invasion_hints(p: dict[str, Any]) -> list[str]:
    kernel, grows = str(p["kernel"]), str(p["growth"])
    scale, r0 = float(p[_SCALE[kernel]]), float(p["r0"])
    dx = float(p["domain_length"]) / (float(p["grid_points"]) - 1.0)
    out: list[str] = []
    if grows == "allee-step":
        share = float(p["allee_threshold"]) / float(p["capacity"])
        if share < 0.5:
            step = analytic.allee_spread_per_generation(kernel, share, scale)
            critical = analytic.allee_critical_range(kernel, share, scale)
            out.append(f"Allee threshold at {share:.3g} of the capacity: an occupied range "
                       f"longer than {critical:.3g} spreads, a shorter one collapses (the "
                       f"source's Eq. 28); a wide range advances by {step:.3g} per generation "
                       "at each end (Eq. 27).")
        elif share < 1.0:
            step = analytic.allee_spread_per_generation(kernel, share, scale)
            out.append(f"Allee threshold at {share:.3g} of the capacity, above one half: every "
                       f"occupied range shrinks, a wide one by {-step:.3g} per generation at "
                       "each end (the source's Eq. 27).")
    elif r0 <= 1.0:
        out.append("R0 is not above 1: the population does not grow and there is no invasion.")
    elif kernel in ("normal", "laplace"):
        speed = analytic.invasion_speed(kernel, r0, scale)
        out.append(f"The front settles to a constant speed of {speed:.4g} per generation (the "
                   "source's Eqs. 9a-b). The advance per generation approaches it from below, "
                   "slowly: the gap shrinks in proportion to 1/generation.")
    elif kernel == "root-exponential":
        rate = 2.0 * (math.log(r0) / scale) ** 2
        out.append("Fat-tailed kernel: no constant speed. The extent grows with the square of "
                   f"the number of generations and the advance grows by {rate:.4g} every "
                   "generation (from the source's Eq. 21).")
    else:
        out.append("Cauchy kernel: no constant speed; with linear growth the extent grows "
                   "faster than geometrically (the source's Eq. 24).")
    width = {"normal": 1.0 / math.sqrt(2.0 * scale), "laplace": 1.0 / scale,
             "root-exponential": 1.0 / (scale * scale), "cauchy": scale}[kernel]
    if dx > 0.5 * width:
        out.append(f"The grid spacing {dx:.3g} is coarse for this kernel, whose width is about "
                   f"{width:.3g}: use more grid points or a shorter domain.")
    return out


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to the thresholds and speeds."""
    try:
        if _seizure(spec.rule):
            return _seizure_hints(p)
        if _invasion(spec.rule):
            return _invasion_hints(p)
    except (ValueError, TypeError, KeyError, ArithmeticError):  # values the check refuses
        return []
    return []
