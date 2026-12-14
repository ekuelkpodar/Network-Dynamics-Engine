"""Explanations for the mutualistic community (PM-201), the epidemic with a
water reservoir (PM-267) and the competition of two languages (PM-175).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic_ecology as formulas
from .spec import ModelSpec, OdeRule

_SYSTEMS = ("language-competition", "siwr", "mutualistic-network")
#: above this many species the regime of the community is not worked out for a hint
_MAX_HINT_SPECIES = 400


def _kind(rule: Any) -> str:
    if isinstance(rule, OdeRule) and rule.system in _SYSTEMS:
        return str(rule.system)
    return ""


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    kind = _kind(rule)
    if kind == "language-competition":
        return [
            "Everybody in the population speaks exactly one of two languages, X or Y. The model "
            "follows one number: the share x of the population that speaks X.",
            "A speaker of Y switches to X at the rate c·s·x^a per unit of time: faster when more "
            "people speak X and when X has a higher status s. A speaker of X switches to Y at the "
            "rate c·(1−s)·(1−x)^a: the same rule with the two languages exchanged, Y having the "
            "status 1−s.",
            "The share x therefore changes at the rate (1−x)·c·s·x^a − x·c·(1−s)·(1−x)^a.",
            "With an exponent a above 1, as the source finds for all its data, there is a tipping "
            "point: a language that starts below it loses all its speakers, one that starts above "
            "it takes over. The two languages do not coexist.",
            "There is no network and no randomness: everyone hears everyone. A run has no natural "
            "end and needs a time limit, in units of 1/c.",
        ]
    if kind == "siwr":
        return [
            "The population is divided into susceptible (s), infected (i) and recovered (r) shares, "
            "as in the SIR model. A fourth quantity, w, is the amount of pathogen in a shared water "
            "source, scaled so that w = 1 is the level a wholly infected population would keep up.",
            "A susceptible person is infected in two ways: by infected people, at the rate β_I times "
            "the infected share, and by the water, at the rate β_W times the level w.",
            "Infected people recover at the rate γ and are then immune. They also shed the pathogen "
            "into the water: the level w moves towards the infected share i at the rate ξ, which "
            "is also the rate at which the pathogen decays in the water.",
            "With a birth rate μ above 0, people are born susceptible and die at the same rate in "
            "every group, so the population stays constant and the infection can persist.",
            "There is no network and no randomness: everyone can meet everyone and uses the same "
            "water. A run has no natural end and needs a time limit, in the unit of time of the "
            "rates (days for the default values).",
        ]
    if kind == "mutualistic-network":
        return [
            "Every node is a species, a plant or an animal, and carries one number: its abundance. "
            "A link joins a plant and an animal that benefit each other (pollination, seed "
            "dispersal). No link joins two plants or two animals.",
            "A species grows at its own rate α per individual. Its growth is reduced by competition "
            "with every species of its own group: by β0 times its own abundance and by ρ·β0 times "
            "the abundance of each other species of the group.",
            "Its growth is raised by its partners: by γ0 times their total abundance when that is "
            "small. The benefit saturates: it cannot exceed 1/h, where h is the handling time.",
            "Written out for a plant i: dN_i/dt = N_i·[α_i − Σ_j β_ij N_j + m_i/(1 + h·m_i)], with "
            "m_i = Σ_k γ_ik N_k summed over its animal partners. Animals follow the same equation "
            "with the two groups exchanged.",
            "As in the source's simulation, the growth rates, the competition coefficients and the "
            "strengths of the links can each be drawn at random within a spread around their "
            "values, and the initial abundances are drawn between 0 and 1.",
            "The abundances settle at a fixed point. A species whose abundance falls towards zero "
            "has died out. A run has no natural end and needs a time limit.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not one of this module's."""
    kind = _kind(rule)
    if kind == "language-competition":
        return [
            "share_x and share_y: the shares of the population speaking X and Y over time; they add "
            "up to 1.",
            "tipping_point (in the summary): the share of X above which X takes over and below which "
            "it dies out (for an exponent above 1). Compare it with the share at the start.",
            "The decline is slow at first, fastest in the middle and slow again at the end, as in "
            "the census curves of the source's Fig. 1.",
        ]
    if kind == "siwr":
        return [
            "susceptible, infected, recovered: the three shares of the population over time; water: "
            "the scaled pathogen level of the water, which follows the infected share with a delay "
            "of about 1/ξ.",
            "r0 (in the summary): the basic reproductive number (β_I + β_W)/(γ + μ); growth_rate: the "
            "rate at which a new outbreak grows at first, which is lower the more of the "
            "transmission goes through the water.",
            "peak_infected and peak_time: the height and time of the peak of the infected share.",
            "final_size_predicted (without births): the recovered share the outbreak must end with, "
            "from the source's conserved quantity. Compare it with final_recovered; they agree "
            "once the run is long enough for the infection and the water to have cleared.",
        ]
    if kind == "mutualistic-network":
        return [
            "plant_abundance and animal_abundance: the total abundance of each group over time.",
            "plants_present and animals_present: the number of species of each group whose abundance "
            "is above 0.000001. A species that dies out declines exponentially, so the counts "
            "keep falling slowly for a long time; give a long time limit to count the survivors.",
            "late_change (in the summary): how much the two totals still moved over the last tenth "
            "of the run; near zero when the fixed point has been reached.",
            "A single run also stores, for every species, its abundance, its group, its growth "
            "rate, its number of partners and whether it is present.",
        ]
    return None


def _language_hints(p: dict[str, Any]) -> list[str]:
    s, a, x0 = float(p["status"]), float(p["exponent"]), float(p["share_0"])
    out = []
    if a != 1.0 and 0.0 < s < 1.0:
        tip = formulas.language_tipping_point(s, a)
        if a > 1.0:
            fate = ("X starts above it and takes over" if x0 > tip else
                    "X starts below it and dies out" if x0 < tip else "X starts exactly on it and stays")
            out.append(f"Tipping point x* = {tip:.4g} (own algebra from the source's Eq. 1): {fate}.")
        else:
            out.append(f"With an exponent below 1 the two languages coexist: x settles at {tip:.4g} "
                       "(own algebra; the source's data all give an exponent above 1).")
    elif a == 1.0:
        out.append("With the exponent 1 the equation is the logistic equation: X grows when its "
                   "status is above 1/2 and declines when it is below.")
    else:
        out.append("With a status of 0 or 1 one language has no status at all and nobody switches to it.")
    out.append("The source finds a = 1.31 ± 0.25 for 42 regions and statuses between 0.26 and 0.46 "
               "for the endangered languages of its Fig. 1.")
    out.append("The run needs a time limit, in units of 1/c.")
    return out


def _siwr_hints(p: dict[str, Any]) -> list[str]:
    b_i, b_w = float(p["person_rate"]), float(p["water_rate"])
    gamma, xi, mu = float(p["recovery_rate"]), float(p["decay_rate"]), float(p["birth_rate"])
    r0 = formulas.siwr_r0(b_i, b_w, gamma, mu)
    growth = formulas.siwr_growth_rate(b_i, b_w, gamma, xi, mu)
    out = [f"R0 = (β_I + β_W)/(γ + μ) = {r0:.4g} (the source's Eq. 7): "
           + ("an outbreak occurs." if r0 > 1 else "no outbreak; the infection dies out.")]
    out.append(f"Initial growth rate λ = {growth:.4g} per unit of time (Eq. 9). The same R0 with "
               f"direct transmission only would grow at {(r0 - 1) * (gamma + mu):.4g}.")
    if r0 > 1 and mu > 0:
        s, i, _w = formulas.siwr_endemic_state(b_i, b_w, gamma, mu)
        out.append(f"With births the infection persists: the run approaches s = {s:.4g}, "
                   f"i = w = {i:.4g} (Eq. 8), from every start with infection.")
    elif r0 > 1 and mu == 0:
        size = formulas.siwr_final_size(r0)
        out.append(f"Without births the outbreak burns out; a new outbreak in a wholly susceptible "
                   f"population infects the share Z = {size:.4g} in all (Eq. 27).")
    if xi > 0:
        out.append(f"The pathogen lasts 1/ξ = {1 / xi:.4g} time units in the water and the infection "
                   f"1/γ = {1 / gamma:.4g}." if gamma > 0 else
                   f"The pathogen lasts 1/ξ = {1 / xi:.4g} time units in the water.")
    else:
        out.append("With ξ = 0 the water never changes: it neither receives nor loses pathogen.")
    out.append("The run needs a time limit, in the unit of time of the rates.")
    return out


def _mutual_hints(graph: Any, p: dict[str, Any]) -> list[str]:
    from .engines.e4_ecology import two_groups
    out = []
    values = {name: float(p[name]) for name in p if name != "n_plants"}
    ratio = formulas.mutualism_ratio(values["competition_plants"], values["competition_animals"],
                                     values["rho_plants"], values["rho_animals"],
                                     values["mutualism_plants"], values["mutualism_animals"])
    out.append(f"Mutualism-to-competition ratio R = {ratio:.4g} (the source's Supplementary Eq. 23).")
    if graph is not None and getattr(graph, "kind", "") == "static" and not graph.directed:
        plant = two_groups(graph, int(float(p["n_plants"])))
        n_p, n_a = int(plant.sum()), int((~plant).sum())
        out.append(f"The network has {n_p} plant species and {n_a} animal species, "
                   f"{graph.n_edges} mutualistic links.")
        if 0 < n_a and n_p + n_a <= _MAX_HINT_SPECIES:
            links = graph.to_scipy().toarray()[np.ix_(plant, ~plant)]
            if n_p > 1 and n_a > 1:
                try:
                    out.append(f"Nestedness (the source's Methods): {formulas.nestedness(links):.3g} "
                               f"for plants, {formulas.nestedness(links.T):.3g} for animals; 1 is "
                               "perfectly nested.")
                except ValueError:
                    pass
            beta_p = formulas.mean_field_competition(n_p, values["competition_plants"], values["rho_plants"])
            beta_a = formulas.mean_field_competition(n_a, values["competition_animals"], values["rho_animals"])
            effective, _p = formulas.mutualism_effective_competition(
                beta_p, beta_a, values["mutualism_plants"] * links, values["mutualism_animals"] * links.T,
                np.zeros(n_p), np.zeros(n_a))
            lowest = float(np.linalg.eigvalsh(0.5 * (effective + effective.T)).min())
            if lowest > 0:
                out.append("Weak mutualism: the effective competition matrix of the plants "
                           "(Supplementary Eq. 5, without the random spreads) is positive definite, "
                           "so abundances stay of the order of the growth rates over the competition.")
            else:
                out.append("Strong mutualism: the effective competition matrix of the plants "
                           "(Supplementary Eq. 5, without the random spreads) is not positive "
                           "definite. Abundances are limited only by the handling times and are of "
                           "the order of 1/(h·γ0); if both handling times are 0 they grow without "
                           "bound and the run ends early with the reason size-limit.")
    if values["growth_spread"] == 0 and values["competition_spread"] == 0 and values["mutualism_spread"] == 0:
        out.append("All three spreads are 0: every species of a group has the same parameters, and "
                   "runs differ only by the initial abundances.")
    out.append("The run needs a time limit; the source's example runs to time 200.")
    return out


def blocking(spec: ModelSpec, rule: Any, graph: Any, p: dict[str, Any],
             max_time: float | None) -> list[str]:
    """Reasons why a run on this network would be refused."""
    if _kind(rule) != "mutualistic-network" or getattr(graph, "kind", "") != "static":
        return []
    from .engines.e4_ecology import MAX_SPECIES, two_groups
    if graph.directed:
        return ["The network of mutualistic links must be undirected."]
    if not 2 <= graph.n_nodes <= MAX_SPECIES:
        return [f"The network must have between 2 and {MAX_SPECIES} nodes (one species per node)."]
    if graph.n_edges == 0:
        return ["The network has no links, so there is no animal species."]
    try:
        two_groups(graph, int(float(p["n_plants"])))
    except ValueError as err:
        text = str(err)
        return [text[0].upper() + text[1:] + "."]
    except (TypeError, KeyError):
        return []
    return []


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the sources' formulas say about the chosen parameters."""
    kind = _kind(spec.rule)
    try:
        if kind == "language-competition":
            return _language_hints(p)
        if kind == "siwr":
            return _siwr_hints(p)
        if kind == "mutualistic-network":
            return _mutual_hints(graph, p)
    except (ValueError, TypeError, KeyError, ZeroDivisionError, np.linalg.LinAlgError):
        return []
    return []
