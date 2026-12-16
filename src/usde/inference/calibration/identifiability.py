"""Identifiability report of a calibration: which parameters the data determine, and which combinations.

Rules (also in docs/AUTOUNDE.md):

* a parameter is **identified** when its profile is not flat (it rises by at least 1.92
  NLL units on both sides of the estimate within the search range) and neither end of
  its 95 % profile interval is a search bound;
* a parameter whose profile is **flat** is reported as not identified: the data are
  consistent with values up to a search bound on at least one side; so is a parameter
  whose interval reaches a search bound (the data bound it on one side only);
* a pair is **strongly correlated** when the correlation of the normal approximation
  (inverse Hessian, transformed coordinates) exceeds 0.9 in absolute value;
* a **combination** is reported when the model defines it (early growth rate of
  SIR-type models: ``r = beta S0 - gamma`` well mixed, ``r = beta (<k^2>/<k> - 2) -
  gamma`` on a known network); it is identified under the same profile rule;
* the **network** is never reported as identified: a known network was given, not
  inferred; mean-field and graph-family fits assume a network structure.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from ...schemas import Num, Record
from .fit import CalibrationResult, ParameterCorrelation, ProfileLikelihood

STRONG_CORRELATION = 0.9


class IdentifiedCombination(Record):
    name: str
    formula: str = ""
    estimate: Num = None
    low: Num = None
    high: Num = None
    identified: bool = False
    flat: bool = False


class IdentifiabilityReport(Record):
    model: str
    identified: list[str] = Field(default_factory=list)
    #: every profiled parameter that is not identified (flat, or an interval end at a search bound)
    not_identified: list[str] = Field(default_factory=list)
    flat: list[str] = Field(default_factory=list)
    #: intervals that reach a search bound on at least one side
    at_bound: list[str] = Field(default_factory=list)
    correlated_pairs: list[ParameterCorrelation] = Field(default_factory=list)
    combinations: list[IdentifiedCombination] = Field(default_factory=list)
    network: dict[str, Any] = Field(default_factory=dict)
    summary: list[str] = Field(default_factory=list)
    rules: str = ""


RULES = ("identified: the profile rises by at least 1.92 NLL units on both sides of the estimate and neither end of "
         "the 95 % profile interval is a search bound; flat: the profile rises by less than 1.92 over the whole "
         f"search range on at least one side; strongly correlated: |r| > {STRONG_CORRELATION} in the normal "
         "approximation (inverse Hessian, log scale for positive parameters). The network is never reported as "
         "identified.")


def _identified(pl: ProfileLikelihood) -> bool:
    return not pl.flat and not pl.low_at_bound and not pl.high_at_bound


def identifiability_report(result: CalibrationResult) -> IdentifiabilityReport:
    """Summarise flat profiles, strongly correlated pairs and identified combinations of a calibration."""
    rep = IdentifiabilityReport(model=result.model, rules=RULES)
    for pl in result.profiles:
        if pl.flat:
            rep.flat.append(pl.name)
        if pl.low_at_bound or pl.high_at_bound:
            rep.at_bound.append(pl.name)
        if _identified(pl):
            rep.identified.append(pl.name)
        else:
            rep.not_identified.append(pl.name)
    rep.correlated_pairs = [c for c in result.correlations if c.r is not None and abs(c.r) > STRONG_CORRELATION]
    formula = str(result.model_info.get("growth_rate", ""))
    for pl in result.derived_profiles:
        rep.combinations.append(IdentifiedCombination(
            name=pl.name, formula=formula if pl.name == "growth_rate" else "", estimate=pl.estimate, low=pl.low,
            high=pl.high, identified=_identified(pl), flat=pl.flat))
    net = result.network_approach or {}
    approach = str(net.get("approach", "none (the model has no network)"))
    rep.network = {"approach": approach, "identified": False,
                   "statement": _network_statement(approach, net)}
    s = rep.summary
    if not result.profiles:
        s.append("No profiles were computed, so identifiability was not assessed.")
    if rep.identified:
        s.append("Identified by these data: " + ", ".join(rep.identified) + ".")
    if rep.flat:
        s.append("Not identified (flat profile on at least one side): " + ", ".join(rep.flat) + ".")
    extra = [n for n in rep.at_bound if n not in rep.flat]
    if extra:
        s.append("Interval reaches a search bound (only one-sided information): " + ", ".join(extra) + ".")
    for c in rep.correlated_pairs:
        s.append(f"{c.a} and {c.b} are strongly correlated (r = {c.r:.3f}): the data mainly determine a "
                 "combination of them.")
    for cb in rep.combinations:
        state = "identified" if cb.identified else "not identified"
        s.append(f"The combination {cb.name} ({cb.formula}) is {state}: estimate {cb.estimate:.4g}, 95 % profile "
                 f"interval [{_f(cb.low)}, {_f(cb.high)}].")
    s.append(rep.network["statement"])
    return rep


def _network_statement(approach: str, net: dict[str, Any]) -> str:
    if approach.startswith("known"):
        return ("The network was given (known network), not inferred: the parameters are conditional on it and "
                "the network is not identified by this calibration.")
    if approach.startswith("mean-field"):
        return ("The network is not identified. The fit assumes a well-mixed population (mean-field: beta_mf = "
                "beta x mean degree); per-edge rates are not determined without knowing the network.")
    if approach.startswith("graph family"):
        return (f"The network is not identified. The fit assumes the network is a typical member of the "
                f"{net.get('generator', '')} family (nuisance sampling over seeded draws); the parameters are "
                "conditional on that family.")
    return "No network is involved in this model."


def _f(x: float | None) -> str:
    return "-" if x is None else f"{x:.4g}"


__all__ = ["RULES", "IdentifiabilityReport", "IdentifiedCombination", "identifiability_report"]
