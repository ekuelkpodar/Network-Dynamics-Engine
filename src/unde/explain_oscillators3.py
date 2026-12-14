"""Plain-language explanation of the limit-cycle oscillators with all-to-all
coupling (PM-061).  Hooked into :mod:`unde.explain`; each function returns
``None`` (or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from . import analytic_oscillators3 as closed
from .spec import ModelSpec, OdeRule


def _mine(rule: Any) -> bool:
    return isinstance(rule, OdeRule) and rule.system == "stuart-landau"


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if not _mine(rule):
        return None
    return [
        "There is no network of links: every oscillator is coupled equally to all the others.",
        "An oscillator is a point that circles the origin of a plane. Left alone it settles on the "
        "circle of radius 1 and goes round at its own natural frequency. Unlike a pure phase "
        "oscillator it can leave that circle: its distance from the origin (its amplitude) can shrink "
        "or grow.",
        "The natural frequencies differ. They are spread over a distribution of width Δ (uniform, "
        "triangular, Gaussian or Lorentzian) and are placed at regular quantiles of it, not drawn at "
        "random. Everything is seen in the frame that turns at the mean frequency, so a population "
        "that has locked to one frequency appears to stand still.",
        "The coupling pulls every oscillator, with strength K, towards the centroid: the average "
        "position of all oscillators. The distance R of the centroid from the origin measures how "
        "much the population acts together.",
        "The pull does two things. It draws the oscillators together, towards a common rhythm, and it "
        "draws them inwards, because the centroid lies nearer the origin than the oscillators "
        "themselves: with a centroid at the origin each one circles at radius sqrt(1 − K) instead "
        "of 1, and for K above 1 it can be pulled into the origin and stop.",
        "The oscillators start at random points of a square around the origin (or all at one point, "
        "or on a circle, as chosen). Nothing else is random.",
        "The equations are integrated in continuous time; the run needs a time limit and stops there. "
        "(A run that would take very long, which can happen with many oscillators and the Lorentzian "
        "distribution because its outermost frequencies are very high, is ended early and says so.)",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not this module's."""
    if not _mine(rule):
        return None
    return [
        "R, the distance of the centroid from the origin, and its coordinates X and Y. The mean and "
        "the largest amplitude of the oscillators, and the speed of the fastest one.",
        "Locking: R settles at a large constant value and the top speed falls to zero; all "
        "oscillators stand still on an arc, the ones with extreme frequencies at its ends and "
        "nearest the origin.",
        "Amplitude death: R, the amplitudes and the speed all fall to zero.",
        "Incoherence: R stays small and jitters (less so with more oscillators), while the mean "
        "amplitude sits at sqrt(1 − K) and the oscillators keep moving.",
        "Partial locking: R is steady but some oscillators, those with extreme frequencies, keep "
        "circling.",
        "Unsteady states: R itself keeps changing for ever, as a regular pulsation (large swings "
        "through the origin, or a small ripple about a locked value) or irregularly (chaos). These "
        "need a few hundred time units to show; the scalars late_min_R and late_max_R give the range "
        "of R over the second half of the run.",
        "For every oscillator its natural frequency, its position, amplitude and phase and its speed "
        "at the end (stored with a single run under 'events').",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen coupling and width sit relative to the source's boundaries."""
    if not _mine(spec.rule):
        return []
    k, width, kind = float(p["coupling"]), float(p["width"]), str(p["frequencies"])
    if k <= 0 or width <= 0 or kind not in closed.STUART_LANDAU_DISTRIBUTIONS:
        return []
    out: list[str] = []
    if k > 1:
        death = closed.stuart_landau_death_width(k, kind)
        if width > death:
            out.append(f"For K = {k:.3g} amplitude death is stable for a width above Δ = {death:.4g} (the "
                       f"source's Eq. 5.1, for infinitely many oscillators); Δ = {width:.3g} is above it, "
                       "so the oscillators should all come to rest at the origin.")
        else:
            out.append(f"For K = {k:.3g} amplitude death needs a width above Δ = {death:.4g} (the source's "
                       f"Eq. 5.1); Δ = {width:.3g} is below it. The source finds frequency locking over "
                       "most of this region, and pulsations or chaos in a small part of it, for K just "
                       "above 1 and Δ between 2/3 and 1.")
    elif k < 1:
        calm = closed.stuart_landau_incoherence_width(k, kind)
        if width > calm:
            out.append(f"For K = {k:.3g} the incoherent state is stable for a width above Δ = {calm:.4g} "
                       f"(the source's Eq. 6.1.14, for infinitely many oscillators); Δ = {width:.3g} is "
                       "above it, so the oscillators should ignore each other. Just above the boundary "
                       "the source also finds chaos for K between 0.8 and 1, depending on the start.")
        else:
            text = (f"For K = {k:.3g} the incoherent state is stable only for a width above "
                    f"Δ = {calm:.4g} (the source's Eq. 6.1.14); Δ = {width:.3g} is below it, so the "
                    "oscillators act together in some way.")
            if kind in ("uniform", "triangle"):
                lock = closed.stuart_landau_locking_width(k, kind)
                number = "7.7.6" if kind == "uniform" else "7.7.7"
                text += (f" The source's series for small K (its Eq. {number}) puts the boundary of "
                         f"frequency locking at Δ = {lock:.4g}: "
                         + ("this width is below it, so they should lock."
                            if width < lock else
                            "this width is above it, so expect partial locking, pulsations or chaos.")
                         + " The series is good to about 1% up to K = 0.3; at K = 0.7 the boundary "
                           "found by simulation lies 3% lower.")
            else:
                text += (" With this distribution the oscillators of extreme frequency cannot lock for "
                         "K below 1 (the source's Sec. 7.2): expect partial locking, or an unsteady "
                         "state.")
            out.append(text)
    else:
        out.append("K = 1 is the border case: amplitude death and the incoherent state both end here, at "
                   "Δ = 1, and a locked state exists only for Δ below 2/3 (the source's Sec. 7.4).")
    n = float(p["oscillators"])
    if n < 100:
        out.append(f"The boundaries are for infinitely many oscillators; with {n:.0f} they are only a guide.")
    return out
