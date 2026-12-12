"""Explanations for three models run by engine E4: Ross-Macdonald transmission
by mosquitoes (PM-163), the vaccination game (PM-265) and the kinase
signalling cascade (PM-312).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import analytic
from .spec import ModelSpec, OdeRule

_SYSTEMS = ("ross-macdonald", "vaccination-sir", "kinase-cascade")


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def _system(rule: Any) -> str | None:
    return rule.system if isinstance(rule, OdeRule) and rule.system in _SYSTEMS else None


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    system = _system(rule)
    if system == "ross-macdonald":
        return [
            "The model follows two shares: the share of humans who are infected and the share of "
            "mosquitoes that are infectious. Humans and mosquitoes are each treated as one "
            "well-mixed population.",
            "Humans: each person receives m × a bites per day, of which the share of infectious "
            "mosquitoes is infectious, and each such bite infects with probability b. Only people "
            "who are not infected can become so. Infected people recover at rate r and can be "
            "infected again.",
            "Mosquitoes: each bites humans a times per day; a bite on an infected person infects "
            "the mosquito with probability c. Mosquitoes die at rate g and are replaced by "
            "uninfected ones, so their number stays the same.",
            "The pathogen needs v days in the mosquito before the mosquito is infectious. In the "
            "default form (Smith and McKenzie) this is counted as a loss: only the share e^(-g v) "
            "of infected mosquitoes lives long enough, but the waiting itself is left out. The "
            "other two forms of the parameter 'form' ignore the latent period altogether; the "
            "first of them also takes every bite on an infected person to infect the mosquito.",
            "The run starts with a small share of humans infected and no infectious mosquito, "
            "unless you give starting shares.",
            "There is no network and no randomness: the same settings always give the same curves. "
            "The equations are integrated numerically to high accuracy up to the time limit you "
            "set; time is in days.",
        ]
    if system == "vaccination-sir":
        r, r0, f = _sym(spec, "r"), _sym(spec, "R0"), _sym(spec, "f")
        return [
            "The game: every parent decides whether to vaccinate a child. Vaccinating carries a "
            "perceived risk; not vaccinating carries the perceived risk of the disease times the "
            f"chance of ever catching it. Only the ratio of the two risks matters: {r}.",
            "The chance of catching the disease falls as more children are vaccinated and is zero "
            "once coverage reaches the level that eliminates the disease. So if everyone else "
            "vaccinates, the best choice for one family is not to.",
            "The stable outcome is the uptake at which the two risks are equal: nobody gains by "
            "changing their mind. It is always below the level that eliminates the disease. If the "
            "vaccine seems riskier than the chance of infection with nobody vaccinated, the stable "
            "outcome is that nobody vaccinates.",
            "The epidemic: the population is divided into susceptible, infectious and immune "
            "people. People are born and die at the same rate; a fixed share of newborns is "
            "vaccinated and immune for life, the others are susceptible. Susceptible people are "
            f"infected by contact with infectious ones ({r0} new cases per case when everyone is "
            "susceptible), recover after one infectious period on average, and are then immune.",
            "By default the share vaccinated is the stable outcome of the game; with uptake set to "
            "'given' it is the value of p. The uptake does not change during a run: the source "
            "analyses which uptake is stable, not how people get there.",
            "The run starts from the steady state without any vaccination, as if vaccination began "
            "at time 0, unless you give starting shares. Time is counted in infectious periods; "
            f"{f} is the infectious period as a fraction of a lifetime.",
            "There is no network and no randomness. The equations are integrated numerically to "
            "high accuracy up to the time limit you set.",
        ]
    if system == "kinase-cascade":
        return [
            "Three enzymes (kinases) form a chain. The first is switched on by the input enzyme E1. "
            "The active first kinase switches on the second, and the active second kinase switches "
            "on the third. An opposing enzyme at each level switches the kinase off again.",
            "The second and the third kinase need two modifications to be active, added one at a "
            "time: the activating enzyme binds, adds one, lets go, and has to bind again for the "
            "second. The first kinase needs one.",
            "Every one of the ten reactions works the same way: enzyme and substrate meet and form "
            "a complex; the complex either falls apart unchanged or the enzyme does its work and "
            "releases the product. Rates follow from how much of each is present (mass action). "
            "This gives 22 kinds of molecule, counting the complexes.",
            "Each reaction is described by its Michaelis constant (the substrate concentration at "
            "which the enzyme works at half its top speed) and its catalytic rate. The totals of "
            "the three kinases and of the four other enzymes never change; molecules only move "
            "between forms.",
            "The run starts with nothing activated and no complex formed, unless you give the 22 "
            "starting concentrations. It then shows how the three levels switch on and settle.",
            "There is no network and no randomness. The equations are stiff (some reactions are "
            "thousands of times faster than others) and are integrated with a solver made for "
            "that, to high accuracy, up to the time limit you set.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    system = _system(rule)
    if system == "ross-macdonald":
        return [
            "Infected humans: the share of people infected (the parasite rate). It rises along an "
            "S-shaped curve to a steady level when R0 is above 1 and dies out when it is below.",
            "Infectious mosquitoes: the share of mosquitoes that can pass the pathogen on (the "
            "sporozoite rate). It stays far below the human share.",
            "Inoculation rate: infectious bites per person per day (m × a × the infectious share).",
            "Force of infection: new infections per uninfected person per day (b × the inoculation "
            "rate).",
            "R0 and the vectorial capacity for the chosen parameters, and the steady shares the "
            "equations predict, are listed with the results.",
            "Try halving the number of mosquitoes, then halving their lifespan (doubling g): the "
            "second lowers R0 far more.",
        ]
    if system == "vaccination-sir":
        return [
            "Susceptible and infectious: the shares of the population that can catch the disease "
            "and that are spreading it. After the start they swing in slowly fading waves around "
            "the steady state.",
            "Infection risk: the chance that a susceptible person is infected rather than dying "
            "uninfected, at the current level of infection. At the stable uptake it settles at "
            "the relative risk r: the two risks are then equal.",
            "Vaccination incentive: infection risk minus r. Positive means vaccinating is the "
            "better choice for an individual, negative the opposite; at the stable uptake it "
            "settles at zero.",
            "The uptake used, the stable uptake of the game and the coverage that would eliminate "
            "the disease are listed with the results.",
            "Try uptake 'given' with p just above and just below the stable value, or raise r "
            "above 1 − 1/R0: nobody vaccinates then.",
        ]
    if system == "kinase-cascade":
        return [
            "MAPKKK active, MAPKK active, MAPK active: the free active form of each of the three "
            "kinases as a share of that kinase's total, over time.",
            "How far each level is switched on once the curves are flat. Run again with a slightly "
            "larger or smaller input: the last kinase goes from almost off to almost fully on over "
            "a much narrower range of input than the first.",
            "Late change: how much the shares still moved in the last tenth of the run. If it is "
            "not close to zero, the run was too short to settle.",
            "The 22 concentrations at the end of the run are stored with the results.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the source's own analysis says about the chosen parameters."""
    system = _system(spec.rule)
    out: list[str] = []
    if system == "ross-macdonald":
        m, a, b, c, g, v, r = (float(p[k]) for k in ("m", "a", "b", "c", "g", "v", "r"))
        form = str(p["form"])
        if not g > 0:
            return ["g = 0: mosquitoes never die; the model needs a positive death rate."]
        r0 = analytic.ross_macdonald_r0(m, a, b, c, g, v, r, form)
        x, z = analytic.ross_macdonald_endemic(m, a, b, c, g, v, r, form)
        if math.isinf(r0):
            out.append("r = 0: nobody recovers, so any infection ends with everyone infected.")
        elif r0 > 1:
            out.append(f"R0 = {r0:.3g} is above 1: the infection persists and settles at {x:.3g} of "
                       f"the humans infected and {z:.3g} of the mosquitoes infectious (steady state "
                       "of the equations, own derivation).")
        else:
            out.append(f"R0 = {r0:.3g} is not above 1: the infection dies out.")
        if form == "smith-mckenzie" and r > 0 and min(a, b, c) > 0:
            dense = analytic.ross_macdonald_critical_density(a, b, c, g, v, r)
            out.append(f"The infection sustains itself above {dense:.3g} mosquitoes per human (here "
                       f"m = {m:g}). The vectorial capacity is "
                       f"{analytic.ross_macdonald_vectorial_capacity(m, a, g, v):.3g} infectious bites "
                       "per infectious person per day (the source's formulas).")
        elif form != "smith-mckenzie":
            out.append(f"The form '{form}' ignores the latent period v in the mosquito, so its R0 "
                       "lacks the factor e^(-g v) of Macdonald's formula.")
    if system == "vaccination-sir":
        r0, risk = float(p["R0"]), float(p["r"])
        crit = analytic.vaccination_critical_coverage(r0)
        stable = analytic.vaccination_equilibrium_uptake(risk, r0)
        uptake = stable if p["uptake"] == "equilibrium" else float(p["p"])
        if r0 <= 1:
            out.append(f"R0 = {r0:g} is not above 1: the disease dies out without any vaccination, "
                       "and nobody has a reason to vaccinate.")
            return out
        if stable > 0:
            out.append(f"Stable uptake of the game: {stable:.3g} (the source's Eq. 17), below the "
                       f"coverage {crit:.3g} that would eliminate the disease.")
        else:
            out.append(f"r = {risk:g} is at or above 1 − 1/R0 = {crit:.3g}, the risk of infection when "
                       "nobody is vaccinated: the stable outcome is that nobody vaccinates "
                       "(the source's Eq. 18).")
        chance = float(analytic.vaccination_infection_probability(uptake, r0))
        if uptake >= crit:
            out.append(f"With {uptake:.3g} vaccinated the disease is eliminated: coverage is at or "
                       f"above {crit:.3g}.")
        else:
            side = "more" if chance > risk else "less" if chance < risk else "exactly as"
            out.append(f"With {uptake:.3g} vaccinated an unvaccinated person is eventually infected "
                       f"with probability {chance:.3g} (the source's Eq. 15), {side} than r = {risk:g}"
                       + ("." if side == "exactly as" else
                          ": vaccinating is the better choice for an individual." if side == "more" else
                          ": not vaccinating is the better choice for an individual."))
    if system == "kinase-cascade":
        km = np.atleast_1d(np.asarray(p["Km"], np.float64))
        kcat = np.atleast_1d(np.asarray(p["kcat"], np.float64))
        if km.size in (1, 10) and np.all(km > 0):
            out.append(f"The second kinase is present at {float(p['KK_tot']) / float(km.max()):.3g} to "
                       f"{float(p['KK_tot']) / float(km.min()):.3g} times the Michaelis constants and the "
                       f"third at {float(p['K_tot']) / float(km.max()):.3g} to "
                       f"{float(p['K_tot']) / float(km.min()):.3g} times. Enzymes working on substrates "
                       "well above their Michaelis constant are saturated, which sharpens the switch "
                       "(the source's 'zero-order ultrasensitivity').")
        defaults = all(np.allclose(np.asarray(p[q.name], np.float64), np.asarray(q.default, np.float64))
                       for q in spec.params if q.name not in ("E1_tot", "dissociation"))
        if defaults:
            out.append("With these concentrations and Michaelis constants the source reports that "
                       "the three kinases respond like enzymes with Hill coefficients 1.0, 1.7 and "
                       "4.9: the input has to rise 81-fold, 13-fold and 2.5-fold to take them from 10% "
                       "to 90% of their largest response. The last kinase is half on at an input of "
                       "about 0.0042 nM (computed here).")
        elif kcat.size in (1, 10) and float(kcat.max()) > float(kcat.min()):
            out.append("The catalytic rates differ between reactions; the source's results are for "
                       "the case reproduced here with equal rates.")
        out.append("unde.analytic.kinase_cascade_hill computes the Hill coefficients for any "
                   "concentrations and Michaelis constants (a few seconds).")
    return out
