"""Explanations for the fire-diffuse-fire model of calcium waves (PM-241).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic
from .spec import ModelSpec, OdeRule


def _mine(rule: Any) -> bool:
    return isinstance(rule, OdeRule) and rule.system == "fire-diffuse-fire"


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not _mine(rule):
        return None
    return [
        "Release sites sit on a line, a distance d apart, in a medium in which calcium diffuses "
        "with coefficient D. Before anything happens the calcium concentration is at its basal "
        "level everywhere.",
        "A site fires the first time the concentration at its position reaches the threshold. It "
        "then releases calcium at a constant rate for a time τ, the amount σ in total, and never "
        "fires again.",
        "The released calcium spreads by diffusion, raises the concentration at the next site, and "
        "that site fires in turn: fire, diffuse, fire.",
        "Two ratios decide what happens. Γ is the concentration one site releases into its share "
        "of the volume (σ/d³) divided by the rise needed to reach the threshold: a wave needs Γ "
        "above 1. β = Dτ/d² compares the time a site stays open with the time calcium takes to "
        "diffuse from one site to the next: for small β the wave advances in jumps, one site at "
        "a time (saltatory); for large β many sites are open at once and the wave moves smoothly "
        "(continuous).",
        "The run starts with the first few sites of the array firing: all together at time 0, or "
        "one after the other at the pace of the steady wave, as chosen.",
        "Nothing is approximated on a grid: between two firings the concentration is known "
        "exactly, and the engine finds the moment the next site reaches the threshold. There is "
        "no randomness and no network.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not this module's."""
    if not _mine(rule):
        return None
    return [
        "sites_fired: how many sites have fired so far. A wave shows as a steady climb; a wave "
        "that fails stops climbing.",
        "sites_open: how many sites are releasing at this moment. One (or none) for a saltatory "
        "wave, many for a continuous one.",
        "front_position: position of the last site that fired, in micrometres. Its slope is the "
        "speed of the wave.",
        "concentration_ahead: calcium concentration at the next site that has not fired, in "
        "micromolar; that site fires when it reaches the threshold.",
        "wave_speed (in the summary): speed over the last five firings, in µm/s; 0 if no site "
        "beyond the initial ones fired twice. The firing time of every site and the "
        "concentration at every site at the end are stored with a single run.",
    ]


def _block_peak(gamma: float, beta: float, block: int) -> float:
    """The highest level a block of sites firing together produces at the next site."""
    from .engines.e4_transients import fdf_kernel
    times = np.geomspace(1e-3, 1e4, 1400)
    distance = np.arange(1.0, block + 1.0)
    return float(gamma * fdf_kernel(distance[None, :], times[:, None], beta).sum(axis=1).max())


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the source's analysis says about the chosen parameters."""
    if not _mine(spec.rule):
        return []
    try:
        d, diffusion, tau = float(p["spacing"]), float(p["diffusion"]), float(p["open_time"])
        gamma = analytic.fdf_release_ratio(float(p["release"]), d, float(p["threshold"]), float(p["basal"]))
        beta = analytic.fdf_time_ratio(diffusion, tau, d)
        block = int(float(p["initial_sites"]))
    except (ValueError, TypeError):
        return []
    mode = ("saltatory: sites fire one at a time" if beta < 0.1 else
            "continuous: many sites are open at once" if beta > 10 else
            "between the saltatory and the continuous regime")
    out = [f"Γ = {gamma:.3g} and β = {beta:.3g} (the source's Eqs. 1-2). By the source's rule of "
           f"thumb (β below 0.1 or above 10) the wave is {mode}."]
    if gamma <= 1:
        out.append("Γ is not above 1: one site does not release enough to bring its neighbour to "
                   "the threshold, and no wave can travel (the source).")
        return out
    try:
        eta = analytic.fdf_wave_speed(gamma, beta)
    except ValueError:
        out.append("The threshold condition has no steady wave for these values: a wave, if one "
                   "starts, travels unevenly or dies out.")
    else:
        speed = eta * diffusion / d
        out.append(f"Steady wave: {speed:.3g} µm/s, with {1 + speed * tau / d:.3g} sites open at a "
                   "time on average (1 + vτ/d, the source). The speed is computed from the "
                   "threshold condition of a steady wave (own derivation from the source's Eq. 9).")
        if beta > 10:
            out.append(f"Luther's formula √(ΓD/τ) gives {analytic.fdf_luther_speed(gamma, diffusion, tau):.3g} "
                       "µm/s; the source uses it for continuous waves and warns that it is wrong "
                       "for saltatory ones.")
    if p["start"] == "block":
        if gamma <= 2:
            out.append("Γ is not above 2: sites firing together cannot bring the next site to the "
                       "threshold however many they are (they raise it to less than Γ/2 of the "
                       "way). Use start = 'steady-wave' to study such waves.")
        else:
            peak = _block_peak(gamma, beta, block)
            out.append(f"The {block} initial sites raise the next site to {peak:.3g} times the rise "
                       "it needs: " + ("the wave starts." if peak >= 1 else
                                       "not enough to start a wave; use more initial sites."))
    return out
