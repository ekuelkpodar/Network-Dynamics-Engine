"""Explanations for the epidemic-type aftershock model (PM-098) and the log
Gaussian Cox process (PM-293).

:mod:`unde.explain` asks this module; each function returns ``None`` (or
nothing) for every other model.
"""

from __future__ import annotations

import math
from typing import Any

from . import analytic_points2 as results
from .spec import LogGaussianCoxRule, MarkedHawkesRule, ModelSpec


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, MarkedHawkesRule):
        mu, k, c, p = (_sym(spec, x) for x in (rule.background, rule.productivity, rule.offset, rule.exponent))
        beta, b, ref = (_sym(spec, x) for x in (rule.magnitude_effect, rule.magnitude_slope, rule.reference))
        return [
            "The model produces earthquakes (shocks) one after another in time; each has a "
            "magnitude. There is no network and no place: only when, and how large.",
            f"Background shocks occur spontaneously at the constant rate {mu}.",
            "Every shock, whatever its origin, raises the rate of further shocks. A time t after "
            f"a shock of magnitude M the rise is {k} exp({beta} (M - {ref})) / (t + {c})^{p}: it is "
            f"largest just after the shock, stays near that value for about the time {c}, and then "
            "falls slowly, as a power of the time elapsed (the modified Omori law of aftershocks).",
            f"A larger shock sets off more: one unit of magnitude multiplies the rise by exp({beta}).",
            "The rate of shocks at any moment is the background rate plus the rises caused by all "
            "earlier shocks. Aftershocks set off aftershocks of their own in the same way.",
            f"The magnitude of each shock is drawn independently of everything before it: it "
            f"exceeds the smallest magnitude {ref} by a random amount, and the share of shocks above "
            f"a magnitude M falls by a factor of 10^{b} per unit of magnitude (the "
            "Gutenberg-Richter law).",
            "The process never stops by itself, so a run needs a time limit. It starts with no "
            "shocks at time 0.",
        ]
    if isinstance(rule, LogGaussianCoxRule):
        mu, s2, beta = (_sym(spec, x) for x in (rule.mean, rule.variance, rule.scale))
        return [
            "The model produces a pattern of points in a square of side 1 (trees in a forest, "
            "cases of a disease on a map). There is no network and no time.",
            "First a random surface is drawn over the square: a Gaussian random field with mean "
            f"{mu} and variance {s2}. Its values at two places are alike when the places are close; "
            f"how fast the likeness fades with distance is set by the correlation function and "
            f"its scale {beta}.",
            "The density of points at a place is the exponential of the surface there. Where the "
            "surface is high the density is very high, and where it is low there are almost no "
            "points.",
            "Given the surface, the points are scattered independently of each other: the number "
            "of points in any small area is a Poisson number whose mean is the density times the "
            "area.",
            "On the computer the square is cut into a grid of cells and the surface is constant "
            "in each cell, at its value at the centre of the cell.",
            "A run draws one surface and one pattern. It sweeps the square from left to right, "
            "one column of cells per step, and ends at the right edge; no time limit is needed.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, MarkedHawkesRule):
        return [
            "The number of shocks over time, split into background shocks and aftershocks (shocks "
            "set off by an earlier one).",
            "Intensity: the rate of shocks at this moment given the shocks so far. It jumps at "
            "every shock, the more the larger the shock, and decays in between.",
            "Largest magnitude so far. After a large shock the count of shocks climbs steeply: an "
            "aftershock sequence.",
            "One step is one candidate shock that is accepted or not, so the count of shocks stays "
            "the same over many steps.",
            "The record of a run lists every shock: its time, its magnitude and the shock that "
            "set it off (-1 for a background shock).",
        ]
    if isinstance(rule, LogGaussianCoxRule):
        return [
            "Points: the number of points in the part of the square swept so far.",
            "Expected points: the number expected there given the surface that was drawn. The "
            "count of points follows it closely; the surface itself differs from run to run.",
            "Intensity: the mean density of points in the column of cells at the sweep.",
            "At the end: the number of points, the highest and lowest density, and the mean and "
            "variance of the surface over the cells.",
            "Across many runs the number of points varies far more than for points scattered "
            "with a fixed density, because the surface varies as well.",
            "The record of a run lists the place of every point.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to known results (empty for other models)."""
    rule = spec.rule
    out: list[str] = []
    if isinstance(rule, MarkedHawkesRule):
        k, c, expo = float(p[rule.productivity]), float(p[rule.offset]), float(p[rule.exponent])
        beta, b = float(p[rule.magnitude_effect]), float(p[rule.magnitude_slope])
        if not (c > 0 and expo > 0 and b > 0):
            return out
        mean = results.etas_mean_productivity(beta, b)
        if math.isinf(mean):
            out.append(f"β is not below b ln 10 = {b * math.log(10.0):.4g}: large shocks are so "
                       "productive that the mean number of aftershocks of a shock is infinite. Runs "
                       "are dominated by the largest shock and can end at a limit.")
            return out
        out.append(f"A shock sets off exp(β (M - M_r)) times as many aftershocks as one of the "
                   f"reference magnitude; averaged over the magnitudes this factor is {mean:.4g}.")
        if expo <= 1.0:
            year = float(results.omori_integral(365.25, k, c, expo)) * mean
            out.append(f"With p at or below 1 the number of direct aftershocks of a shock grows "
                       f"without bound as time passes, slowly: on average {year:.3g} within 365.25 "
                       "time units of the shock. How many shocks a run has depends on its length "
                       "more than in proportion.")
        else:
            ratio = results.etas_branching_ratio(k, c, expo, beta, b)
            if ratio < 1.0:
                out.append(f"A shock sets off {ratio:.4g} aftershocks on average over all time, so a "
                           f"background shock leads to {1.0 / (1.0 - ratio):.4g} shocks in all, itself "
                           f"included, and in a long run {100.0 * ratio:.3g}% of the shocks are "
                           "aftershocks.")
            else:
                out.append(f"A shock sets off {ratio:.4g} aftershocks on average over all time: 1 or "
                           "more, so the shocks multiply without bound and a long run ends at a limit.")
    if isinstance(rule, LogGaussianCoxRule):
        mu, s2, scale = float(p[rule.mean]), float(p[rule.variance]), float(p[rule.scale])
        name = str(p[rule.correlation])
        if s2 < 0 or not scale > 0 or mu + 0.5 * s2 > 700.0 or s2 > 700.0:
            return out
        rho = results.lgcp_intensity(mu, s2)
        out.append(f"The expected number of points in the square is exp(μ + σ²/2) = {rho:.5g} "
                   "(Moller, Syversveen, Waagepetersen 1998, Eq. 3).")
        m = float(p[rule.grid])
        if m == int(m) and 2 <= m <= 257 and name in results.LGCP_CORRELATIONS:
            var = results.lgcp_grid_count_variance(name, mu, s2, scale, int(m))
            if math.isfinite(var):
                out.append(f"From run to run the number of points has the standard deviation "
                           f"{math.sqrt(var):.4g}; points scattered with a fixed density would have "
                           f"{math.sqrt(rho):.4g}.")
        out.append(f"Two points are exp(σ²) = {math.exp(s2):.4g} times as likely to lie very close "
                   "together as under a fixed density; the excess fades with their distance as "
                   "exp(σ² r(a)) (Eq. 4).")
    return out


def blocking(spec: ModelSpec, rule: Any, graph: Any, p: dict[str, Any], max_time: float | None) -> list[str]:
    """Reasons why a run cannot start, in plain sentences (empty for other models)."""
    if not isinstance(rule, LogGaussianCoxRule):
        return []
    from .engines.e5_cox import LogGaussianCoxEngine

    engine = LogGaussianCoxEngine()
    try:
        engine.check_params(spec, p, rule)
    except ValueError:
        return []  # reported with the other parameter checks
    try:
        engine._check(spec, graph, p, rule)
    except ValueError as exc:
        return [str(exc).removeprefix(f"{spec.id}: ").capitalize() + "."]
    return []
