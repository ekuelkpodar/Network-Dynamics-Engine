"""Explanations for the Lorenz-96 model (PM-275) and for Stommel's two-box model
(PM-292).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

import math
from typing import Any

from . import analytic_boxes as closed
from .spec import ModelSpec, OdeRule


def _ring(rule: Any) -> bool:
    return isinstance(rule, OdeRule) and rule.system == "lorenz96"


def _vessels(rule: Any) -> bool:
    return isinstance(rule, OdeRule) and rule.system == "stommel"


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if _ring(rule):
        return [
            "There are J sites, equally spaced around a circle of latitude, and one number X at "
            "each: some weather quantity such as temperature. There is no network to choose: the "
            "sites form a closed chain, and the site number increases eastward.",
            "Each X changes for three reasons at once: dX_j/dt = (X_{j+1} − X_{j−2}) X_{j−1} − X_j "
            "+ F. The first term carries the quantity along (advection): it involves the next "
            "site to the east and the two sites to the west. Taken over all sites it neither "
            "adds nor removes energy, the sum of X² / 2.",
            "The second term, −X_j, is dissipation: left alone, every X would decay by a factor e "
            "in one time unit (5 days in the source's reading). The third, F, is a constant "
            "forcing that keeps the motion going.",
            "X = F at every site is a steady state. It is stable only for weak forcing. For "
            "stronger forcing small waves grow on it; on 40 sites they settle into a regular wave "
            "that travels westward when F is below about 4, and become irregular (chaotic) "
            "above.",
            "The run starts from random values, or from the steady state with one site nudged, "
            "or from values you give. Unless twin_offset is 0, a second copy (the twin) starts "
            "with one variable changed by that amount and is followed alongside: how fast the "
            "two drift apart is the growth of a small forecast error.",
            "The equations have no end of their own: a run needs a time limit, and they are "
            "integrated numerically to high accuracy up to it. Because the motion is chaotic, the "
            "values at late times cannot be reproduced digit by digit by another program; the "
            "averages can.",
            "The equations are deterministic. Runs differ only in the random start.",
        ]
    if _vessels(rule):
        return [
            "Two stirred vessels of water. The walls of vessel 1 let heat and salt through from "
            "surroundings that are warm and salty; vessel 2 is the mirror image, with cold and "
            "fresh surroundings. Only vessel 1 is followed: x is its salinity and y its "
            "temperature, each as a fraction of the value of its surroundings.",
            "Left alone, both would approach 1, the temperature faster than the salinity: "
            "dy/dτ = 1 − y and dx/dτ = δ (1 − x), with δ below 1.",
            "A pipe at the bottom joins the vessels, and an overflow at the top returns the same "
            "amount. The water in the pipe flows from the denser vessel to the lighter one, at "
            "a rate f = (R x − y) / λ: salt (R x) makes vessel 1 denser, warmth (y) makes it "
            "lighter. f is negative when the temperature difference decides (flow from the cold "
            "to the warm vessel) and positive when the salinity difference does.",
            "The exchange mixes the two vessels and pulls x and y back towards 0, whichever way "
            "the water flows: dy/dτ = 1 − y − |f| y and dx/dτ = δ (1 − x) − |f| x.",
            "The flow depends on the density difference, and the density difference on the "
            "flow. With this feedback the vessels can have three steady states: a fast flow "
            "driven by temperature (stable), a slow flow driven by salinity (stable), and one in "
            "between that is never reached (unstable). Which stable one is reached depends on "
            "the start.",
            "The equations have no end of their own: a run needs a time limit. Time is counted "
            "in units of the time heat needs to pass through the walls; with the default values "
            "the vessels have settled by about time 20.",
            "The equations are deterministic. With start = 'given' every realisation is the same; "
            "with start = 'random' each begins at a random point, and an ensemble shows how often "
            "each flow is reached.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not this module's."""
    if _ring(rule):
        return [
            "mean and sd: the average of X over the sites at this moment, and the spread around "
            "it. Both keep fluctuating when the motion is chaotic.",
            "running_mean and running_sd: the same, averaged over the sites and over all the "
            "time since the start. They settle on the long-term values; the source gives 2.3 and "
            "3.6 for F = 8 on 40 sites. The mean always ends between 0 and F, the spread below "
            "F/2.",
            "twin_error: the root-mean-square difference between the twin and the solution, over "
            "the sites. It grows roughly exponentially while small and then levels off near "
            "√2 times the long-term spread (5.1 for F = 8): the two solutions are then no closer "
            "than two states picked at random. It stays 0 when twin_offset is 0.",
            "late_mean and late_sd (in the summary): the averages over the second half of the "
            "run, which leaves out the first transient. late_energy_ratio is the average of X² "
            "divided by F times the average of X; the source's Eq. 2 says it is 1 in the long run.",
            "error_doubling_time (in the summary): the time in which twin_error doubles, fitted "
            "while it is below 1. One run gives a rough value (it varies by about a fifth from "
            "start to start); the source's 0.42 time units for F = 8 is the long-term average.",
            "The values at all sites at the end are stored with a single run.",
        ]
    if _vessels(rule):
        return [
            "salinity (x) and temperature (y) of vessel 1, as fractions of the values of its "
            "surroundings. Vessel 2 has the opposite values.",
            "flow (f): the flow through the pipe. Negative: the temperature difference decides, "
            "and the water in the pipe runs from the cold to the warm vessel. Positive: the "
            "salinity difference decides, and it runs the other way.",
            "salinity_dominated (in the summary): 1 if the flow at the end is positive, else 0. "
            "In an ensemble with random starts its mean is the share of starts that lead to the "
            "salinity-driven flow.",
            "late_change (in the summary): how much x and y still changed over the last tenth of "
            "the run; close to zero once the vessels have settled.",
        ]
    return None


def _ring_hints(p: dict[str, Any]) -> list[str]:
    sites, forcing = int(float(p["sites"])), float(p["forcing"])
    if sites < 4:
        return []
    critical = closed.lorenz96_critical_forcing(sites)
    out: list[str] = []
    if not math.isfinite(critical):
        return [f"On {sites} sites no small wave can grow on the steady state X = F, whatever the "
                "forcing (the source's Eq. 6 for the waves that fit)."]
    growing = closed.lorenz96_unstable_wavenumbers(sites, forcing)
    if not growing:
        out.append(f"F = {forcing:.3g} is not above {critical:.3g}, the forcing above which the "
                   f"steady state X = F is unstable on {sites} sites (the source's Eq. 6; 8/9 on "
                   "a very long circle). Small departures die out and every X ends at F.")
        return out
    fastest = max(growing, key=lambda m: closed.lorenz96_growth_rate(forcing, 2 * math.pi * m / sites).real)
    rate = closed.lorenz96_growth_rate(forcing, 2 * math.pi * fastest / sites).real
    span = f"{growing[0]} to {growing[-1]}" if len(growing) > 1 else f"{growing[0]}"
    out.append(f"F = {forcing:.3g} is above {critical:.3g}, the forcing above which the steady "
               f"state X = F is unstable on {sites} sites (the source's Eq. 6). Small waves with "
               f"{span} crests around the circle grow; the fastest has {fastest} crests and grows "
               f"by a factor e every {1.0 / rate:.3g} time units.")
    if sites == 40:
        if forcing < 4.0:
            out.append("The source reports for 40 sites that below F = 4 the waves settle into a "
                       "regular wave with 8 crests that travels westward.")
        else:
            out.append("The source reports for 40 sites that above F = 4 the pattern is irregular "
                       "in space and chaotic in time. For F = 8: long-term mean 2.3, spread 3.6, "
                       "small errors double every 0.42 time units (2.1 days); for F = 10 every "
                       "0.3 time units (1.5 days).")
    else:
        out.append("The source's statements about where regular waves end and chaos begins "
                   "(F = 4) and its statistics are for 40 sites.")
    return out


def _vessel_hints(p: dict[str, Any]) -> list[str]:
    ratio, delta, lam = (float(p[name]) for name in ("density_ratio", "transfer_ratio", "resistance"))
    if not (delta > 0 and lam > 0 and ratio >= 0):
        return []
    states = [s for s in closed.stommel_equilibria(ratio, delta, lam) if s[0] != 0]
    parts = [f"f = {f:.3g} (x = {x:.3g}, y = {y:.3g}; "
             f"{closed.stommel_equilibrium_type(ratio, delta, lam, f)})" for f, x, y in states]
    out = [f"With these values there {'is' if len(parts) == 1 else 'are'} {len(parts)} steady "
           f"state{'' if len(parts) == 1 else 's'}: " + "; ".join(parts) + ". Negative f is the "
           "temperature-driven flow, positive f the salinity-driven one."]
    if ratio > 1 and ratio * delta < 1:
        limit = closed.stommel_resistance_limit(ratio, delta)
        side = "below" if lam < limit else "not below"
        out.append(f"R δ = {ratio * delta:.3g} is below 1, the source's condition for three steady "
                   f"states when R > 1; in addition λ must be small enough. For this R and δ the "
                   f"limit is λ = {limit:.3g} (computed here from the source's construction), and "
                   f"λ = {lam:.3g} is {side} it. Raising λ above the limit leaves only the "
                   "salinity-driven flow, and lowering it again does not bring the other back.")
    elif ratio > 1:
        out.append(f"R δ = {ratio * delta:.3g} is not below 1: by the source's condition there is "
                   "one steady state only, whatever λ.")
    else:
        out.append("The source treats R > 1, where two stable flows need R δ < 1; for R below 1 "
                   "its condition for three steady states is R δ > 1.")
    return out


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to the source's thresholds."""
    try:
        if _ring(spec.rule):
            return _ring_hints(p)
        if _vessels(spec.rule):
            return _vessel_hints(p)
    except (ValueError, TypeError, KeyError):
        return []
    return []
