"""Explanations for the patch occupancy model (PM-160) and the host-parasite
models of Anderson and May (PM-309).

:mod:`unde.explain` asks this module; each function returns ``None`` (or
nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from . import analytic_ecology2 as formulas
from .spec import ModelSpec, OdeRule

_SYSTEMS = ("patch-occupancy", "macroparasite")


def _kind(rule: Any) -> str:
    if isinstance(rule, OdeRule) and rule.system in _SYSTEMS:
        return str(rule.system)
    return ""


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    kind = _kind(rule)
    if kind == "patch-occupancy":
        return [
            "A region holds T sites, each of which can support one local population of a species. "
            "The model follows one number: N, the number of sites that are occupied.",
            "Every local population dies out at the rate E, so occupied sites are lost at the rate "
            "E·N.",
            "Every local population sends out migrants at the rate m. A migrant founds a new "
            "local population only if the site it reaches is vacant, which has the probability "
            "1 − N/T. New local populations therefore appear at the rate m·N·(1 − N/T).",
            "Together: dN/dt = m·N·(1 − N/T) − E·N. The number of occupied sites settles at "
            "T·(1 − E/m). When extinction is as fast as migration or faster, it falls to zero: "
            "the species disappears from the whole region although every site could support it.",
            "There is no network and no randomness: a migrant can reach any site. A run has no "
            "natural end and needs a time limit, in the unit of time of the rates (days for the "
            "default values).",
        ]
    if kind == "macroparasite":
        return [
            "The model follows two numbers: H, the number of hosts, and P, the total number of "
            "parasites they carry. The mean number of parasites per host is P/H.",
            "Hosts are born at the rate a and die of other causes at the rate b. A host that "
            "carries i parasites dies at the extra rate α·i (form 'quadratic': α·i²). When a "
            "host dies, its parasites die with it.",
            "A parasite produces transmission stages at the rate λ. Of these the share "
            "H/(H0 + H) reaches a host: nearly all when hosts are many, few when hosts are rare. "
            "A parasite dies inside its host at the rate μ (form 'crowding': μ·i, more when "
            "the host is crowded).",
            "The hosts with many parasites die first, so the loss of parasites depends on how "
            "unevenly they are spread. The model does not follow single hosts. It assumes the "
            "form of the spread: clumped in few hosts (negative binomial, parameter k), at "
            "random (Poisson) or more even than random (positive binomial). The mean square "
            "number of parasites per host is then a known function of P/H.",
            "For the default form: dH/dt = (a − b)·H − α·P and "
            "dP/dt = P·[λ·H/(H0 + H) − (b + μ + α) − α·((k + 1)/k)·P/H].",
            "If the parasite can regulate the host, the two populations approach an equilibrium "
            "or cycle around it. If it cannot, the hosts grow exponentially and the parasites "
            "fall behind.",
            "There is no network and no randomness. A run has no natural end and needs a time "
            "limit, in the unit of time of the rates. It ends early, with the reason size-limit, "
            "if the hosts reach 10^12.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, or ``None`` if the rule is not one of this module's."""
    kind = _kind(rule)
    if kind == "patch-occupancy":
        return [
            "occupied: the number N of local populations over time; occupied_share: N divided by "
            "the number of sites.",
            "equilibrium_occupied (in the summary): T·(1 − E/m), the level N approaches (0 when "
            "extinction is as fast as migration or faster). Compare it with final_occupied.",
            "From a small start the curve is S-shaped: slow, then fast, then slow again as "
            "vacant sites become rare.",
        ]
    if kind == "macroparasite":
        return [
            "hosts and parasites: the two population sizes over time; mean_burden: the mean "
            "number of parasites per host, P/H.",
            "equilibrium_hosts and equilibrium_parasites (in the summary): the equilibrium of the "
            "source's formulas, present only when the parasite can regulate the host. Compare "
            "them with final_hosts and final_parasites.",
            "regulation_threshold: the value the parasite's birth rate λ must exceed for the "
            "parasite to regulate the host.",
            "peak_hosts and peak_parasites: the largest values reached. late_hosts_range: how "
            "much the number of hosts still moved in the second half of the run; near zero when "
            "the equilibrium has been reached, large when the populations cycle.",
        ]
    return None


def _patch_hints(p: dict[str, Any]) -> list[str]:
    m, e, sites = float(p["migration"]), float(p["extinction"]), float(p["sites"])
    out = []
    if m > e:
        level = formulas.levins_equilibrium(m, e, sites)
        out.append(f"Migration exceeds extinction: the occupied sites settle at T·(1 − E/m) = "
                   f"{level:.4g} of {sites:.4g} (the source's Eq. 2), from every start above 0.")
        out.append(f"Near the equilibrium a disturbance dies out at the rate m − E = {m - e:.4g} per "
                   "unit of time (own algebra from Eq. 1).")
    else:
        out.append("Extinction is as fast as migration or faster: the species cannot persist and "
                   "the occupied sites fall to 0 (the source's Fig. 1, line E5).")
    if float(p["occupied_0"]) == 0:
        out.append("With no local population at the start nothing happens: there are no migrants.")
    out.append("The run needs a time limit, in the unit of time of the rates.")
    return out


def _parasite_hints(p: dict[str, Any]) -> list[str]:
    variant, distribution = str(p["form"]), str(p["distribution"])
    a, b, alpha = float(p["host_birth"]), float(p["host_death"]), float(p["pathogenicity"])
    lam, mu = float(p["parasite_birth"]), float(p["parasite_death"])
    h0, k = float(p["transmission"]), float(p["clumping"])
    name = {"linear": "model A", "quadratic": "model B", "crowding": "model C"}[variant]
    if variant == "linear" and distribution == "poisson":
        name = "the Basic model"
    out = [f"This is {name} of the source with a {distribution.replace('-', ' ')} distribution of "
           "the parasites."]
    if not a > b:
        out.append("The hosts do not grow on their own (a ≤ b): they die out with or without the "
                   "parasite.")
    elif not alpha > 0:
        out.append("With α = 0 the parasite does no harm: the hosts grow exponentially.")
    else:
        level = formulas.macroparasite_threshold(variant, distribution, a, b, alpha, mu, k)
        point = formulas.macroparasite_equilibrium(variant, distribution, a, b, alpha, lam, mu, h0, k)
        if point is None:
            out.append(f"The parasite cannot regulate the host: λ = {lam:.4g} does not exceed "
                       f"{level:.4g} (the source's Appendix 3). The hosts grow without bound.")
            if lam < a + mu + alpha:
                out.append("The hosts end up growing at the rate a − b, and the mean number of "
                           "parasites per host falls towards zero, as the source states.")
            else:
                out.append(f"λ exceeds a + μ + α = {a + mu + alpha:.4g}: the parasite slows the "
                           "growth of the hosts below a − b without stopping it, and the mean "
                           "number of parasites per host tends to a constant above zero (own "
                           "algebra from the source's equations; the source says it tends to "
                           "zero).")
        else:
            out.append(f"The parasite can regulate the host: λ = {lam:.4g} exceeds {level:.4g} (the "
                       f"source's Appendix 3). Equilibrium: H* = {point[0]:.4g} hosts and P* = "
                       f"{point[1]:.4g} parasites, {point[1] / point[0]:.4g} per host.")
            damping, restoring = formulas.macroparasite_damping(variant, distribution, a, b, alpha,
                                                                lam, mu, h0, k)
            if damping > 0 and restoring > 0:
                wave = (" in damped oscillations" if damping ** 2 < 4 * restoring else "")
                out.append(f"The equilibrium is stable: disturbances die out{wave} (Eq. 3.13 with "
                           f"A = {damping:.4g}, B = {restoring:.4g}).")
            elif damping == 0:
                out.append("The equilibrium is neutrally stable: the populations cycle forever, "
                           "with an amplitude set by the start (the source's Appendix 2).")
            else:
                out.append("The equilibrium is unstable: the oscillations grow (the source's "
                           "Appendix 3).")
    if distribution == "positive-binomial":
        out.append("With a positive binomial distribution no host can carry more than k′ "
                   "parasites; the equations themselves do not keep the mean P/H below k′, as in "
                   "the source.")
    out.append("The run needs a time limit, in the unit of time of the rates; the source's Figs. 2 "
               "and 4 run to time 15.")
    return out


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the sources' formulas say about the chosen parameters."""
    kind = _kind(spec.rule)
    try:
        if kind == "patch-occupancy":
            return _patch_hints(p)
        if kind == "macroparasite":
            return _parasite_hints(p)
    except (ValueError, TypeError, KeyError, ZeroDivisionError):
        return []
    return []
