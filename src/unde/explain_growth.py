"""Explanations for two models run by engine E4: Gompertz's law of mortality
(PM-026) and the Bouchaud-Mézard wealth model (PM-256).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from . import analytic
from .spec import ModelSpec, OdeRule

_SYSTEMS = ("gompertz", "bouchaud-mezard")


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def _system(rule: Any) -> str | None:
    return rule.system if isinstance(rule, OdeRule) and rule.system in _SYSTEMS else None


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    system = _system(rule)
    if system == "gompertz":
        return [
            "The model follows one number: how many people of a group born together are still "
            "alive at each age.",
            "At every age a share of those still alive dies. That share per year, the death rate, "
            "is multiplied by the same factor q for every year of age: the risk of dying grows "
            "geometrically as people get older.",
            "The result is the curve: number living = d × g^(q^age), with g below 1. The three "
            f"constants are entered as logarithms, the way the source prints them: {_sym(spec, 'log_d')}, "
            f"{_sym(spec, 'loglog_g')} and {_sym(spec, 'log_q')}.",
            f"The run starts at age {_sym(spec, 'start_age')} with the number the curve gives for that "
            "age, unless you give a starting number; time in the run is years after that age.",
            "With q below 1 (a negative logarithm) the same equation describes growth instead: the "
            "number rises towards the ceiling d along a lopsided S-shaped curve, steepest at about "
            "37% of the ceiling and ever slower after that.",
            "There is no network and no randomness: the same settings always give the same curve. "
            "The equation is integrated numerically to high accuracy up to the time limit you set.",
        ]
    if system == "bouchaud-mezard":
        j, s, m = _sym(spec, "J"), _sym(spec, "sigma"), _sym(spec, "m")
        return [
            "Every node holds an amount of wealth. Two things change it, both in proportion to the "
            "wealth itself, so that changing the unit of money changes nothing.",
            f"Investment: each node's wealth is multiplied all the time by its own random return, "
            f"good or bad, independent of everyone else's. {s} sets how strongly returns vary and "
            f"{m} their average.",
            f"Exchange: each node passes wealth to each of its neighbours at a rate proportional to "
            f"what it owns, and receives from them in the same way. {j} sets the rate; by default it "
            "is divided by the mean degree of the network, so that a typical node passes on the "
            f"share {j} of its wealth per unit time. On a weighted network the rate of a link is "
            "multiplied by its weight.",
            "Exchange alone would make everyone equally rich; random returns alone would make "
            "wealth ever more unequal. The balance of the two decides how wealth is spread.",
            "The run starts with equal wealth 1 for every node unless you give starting wealths.",
            f"The equation is stochastic and is integrated in small steps of length {_sym(spec, 'dt')} "
            "(stochastic Heun scheme, Stratonovich reading, as the source specifies). Every run "
            "draws its own random returns, so runs with different seeds differ.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    system = _system(rule)
    if system == "gompertz":
        return [
            "Living: the number still alive at each age.",
            "Mortality: the death rate per person per year at each age; it grows by the same "
            "factor every year.",
            "Deaths: the number dying per year, the product of the two. It is largest at the age "
            "where the death rate equals the natural logarithm of q.",
            "Survival: the share of those alive at the starting age who are still alive at the end.",
        ]
    if system == "bouchaud-mezard":
        return [
            "Mean wealth: the average wealth per node. It grows (or shrinks) exponentially.",
            "Y2: the sum of the squared wealth shares. It is about 1 divided by the number of nodes "
            "when wealth is spread over many, and of order 1 when a few nodes hold most of it "
            "(wealth condensation).",
            "Largest share: the fraction of all wealth held by the richest node.",
            "Gini coefficient: 0 when everyone owns the same, close to 1 when one node owns everything.",
            "Per node: its wealth, and its wealth relative to the average.",
            "Across many runs: how much Y2 and the largest share vary from run to run. When wealth "
            "condenses they vary strongly.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the source's own analysis says about the chosen parameters."""
    system = _system(spec.rule)
    out: list[str] = []
    if system == "gompertz":
        log_q, loglog_g = float(p["log_q"]), float(p["loglog_g"])
        age = float(p["start_age"])
        q = 10.0 ** log_q
        rate = float(analytic.gompertz_mortality(age, loglog_g, log_q))
        if log_q > 0:
            out.append(f"q = {q:.4g}: the death rate grows by {100 * (q - 1):.3g}% per year of age and "
                       f"doubles every {0.30103 / log_q:.3g} years. At the starting age {age:g} it is "
                       f"{rate:.3g} per person per year.")
        elif log_q < 0:
            out.append(f"q = {q:.4g} is below 1: the curve is a growth that slows down, towards the "
                       f"ceiling d = {10.0 ** float(p['log_d']):.4g}. The source only treats q above 1.")
        else:
            out.append("q = 1: the number living does not change.")
    if system == "bouchaud-mezard":
        rate, sigma, m = float(p["J"]), float(p["sigma"]), float(p["m"])
        out.append(f"The average wealth grows at rate {m} + {sigma}² = "
                   f"{analytic.wealth_growth_rate(m, sigma):.3g} per unit time (the source's Eq. 4, for all pairs "
                   "trading). The expected total grows at this rate on any network, because exchange "
                   "only moves wealth between nodes.")
        if sigma > 0:
            mu = analytic.wealth_tail_exponent(rate, sigma)
            out.append(f"J/σ² = {rate / sigma ** 2:.3g}. If every pair of nodes traded (rate J/N per pair), "
                       f"the wealth shares would settle on a distribution with a power-law tail of "
                       f"exponent μ = 1 + J/σ² = {mu:.3g}, reached over a time of about "
                       f"{analytic.wealth_relaxation_time(rate, sigma):.3g}. On a sparse network the "
                       "tail is heavier than that; the source reports that on a random network with 4 "
                       "neighbours on average wealth condenses on a few nodes when J/σ² is below about 0.3.")
        else:
            out.append("σ = 0: no random returns. Exchange alone makes all nodes of a connected "
                       "network equally rich.")
    return out
