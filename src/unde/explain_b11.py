"""Explanations for the models of batch B11 (engines E10 and E7).

:mod:`unde.explain` asks this module after :mod:`unde.explain_b10`; each
function returns ``None`` for every other model.  Each model's sentences
are kept in :data:`HOW` and :data:`WATCH`, keyed by the rule's kind, as
functions of the spec and the rule.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .spec import ModelSpec

Lines = Callable[[ModelSpec, Any], list[str]]
HOW: dict[str, Lines] = {}
WATCH: dict[str, Lines] = {}


def sym(spec: ModelSpec, name: str) -> str:
    """The symbol of parameter ``name``."""
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    f = HOW.get(getattr(rule, "kind", ""))
    return None if f is None else f(spec, rule)


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not one of this module's."""
    f = WATCH.get(getattr(rule, "kind", ""))
    return None if f is None else f(spec, rule)


# ------------------------------------------------------------------ PM-577 radiation
def _radiation_how(spec: ModelSpec, rule: Any) -> list[str]:
    n_l, m = sym(spec, rule.locations_param), sym(spec, rule.population_param)
    share, jobs = sym(spec, rule.commuting_param), sym(spec, rule.job_density_param)
    if rule.uniform_density:
        place = (f"{n_l} locations sit on a square lattice, every one with the same population "
                 f"{m}, which is the uniform density the source uses to connect its law to the "
                 "gravity law.")
    else:
        place = (f"{n_l} locations are scattered at random over a square, with populations "
                 f"spread log-normally around a median of {m} by {sym(spec, rule.spread_param)}.")
    benefit = "exponential" if rule.exponential_benefits else "uniform"
    return [
        place,
        f"A fraction {share} of every location's residents look for a job. Every location "
        f"offers one job per {jobs} residents, and every job has a worth drawn from a "
        f"{benefit} distribution.",
        "A job seeker notes the best job at home, then looks at the other locations from the "
        "nearest outwards and takes the first job anywhere that is better. If nothing "
        "anywhere beats home, the seeker stays.",
        "Only which job is best matters, never by how much, which is why the distribution of "
        "worth drops out: the chance that the best of a set of jobs lies in a given location "
        "is that location's share of the jobs.",
        "So the chance of ending up at a destination is the chance that the best job nearer "
        "than it is at home, less the chance that the best job out to and including it is at "
        "home. Both depend only on how many people live in the origin, in the destination, "
        "and in between: the source's Eq. 2.",
    ]


def _radiation_watch(spec: ModelSpec, rule: Any) -> list[str]:
    lines = [
        "chi2_per_pair: the squared gap between each simulated flux and Eq. 2, in units of its "
        "expected noise, averaged over the pairs with five or more expected commuters. Close "
        "to one means the job search produces exactly the fluxes Eq. 2 predicts.",
        "stayed_home against predicted_stayed_home: the seekers for whom nothing anywhere "
        "beats home, m / M of each origin.",
        "mean_trip_distance against predicted_mean_trip_distance: the average length of a "
        "commute.",
        "the outflow and inflow of each location in the node output, against its population: "
        "a big city surrounded by other big places sends its commuters a short way.",
    ]
    if rule.uniform_density:
        lines.append("distance_exponent: on a uniform lattice the flux falls as distance to "
                     "the minus four, the gravity law with gamma = 4 that the source says Eq. "
                     "2 reduces to.")
    return lines


HOW["radiation"] = _radiation_how
WATCH["radiation"] = _radiation_watch
