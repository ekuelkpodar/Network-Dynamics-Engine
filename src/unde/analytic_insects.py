"""Closed forms for the self-organizing hierarchy (PM-237) and the Ant System
(PM-066).  The functions are re-exported by :mod:`unde.analytic`.

The hierarchy results are those of Bonabeau, Theraulaz and Deneubourg,
Physica A 217, 373 (1995).  All but the first two are results of the source's
mean-field equations (its Eq. 2), in which every individual meets the others
at the rate rho; the source itself reports that the lattice simulation
departs from them (its Sec. 3, end), so they describe the simulation only
qualitatively.  The ant results follow from the formulas of Dorigo, Maniezzo
and Colorni, IEEE Trans. SMC-B 26, 29 (1996).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import optimize

Floats = NDArray[np.float64]

__all__ = ["ant_grid_shortest_tour", "ant_repeated_tour_trail", "ant_transition_probabilities",
           "hierarchy_lattice_side", "hierarchy_linear_profile_variance", "hierarchy_mean_field_critical_density",
           "hierarchy_mean_field_profile", "hierarchy_meeting_rate", "hierarchy_tricritical_eta",
           "hierarchy_win_probability"]


def hierarchy_win_probability(eta: float, force_difference: float) -> float:
    """Probability that an individual wins a fight against one whose force is
    lower by ``force_difference``: 1 / (1 + exp(-eta * difference)) (Sec. 1 of
    the source).  Exact; it is the rule of the model."""
    x = -float(eta) * float(force_difference)
    return 1.0 / (1.0 + math.exp(x)) if x < 700.0 else 0.0


def hierarchy_lattice_side(individuals: int, density: float) -> int:
    """Side L of the square lattice used for ``individuals`` individuals at
    ``density`` per site: the whole number nearest to sqrt(N / density), made
    larger if needed until the lattice can hold them two to a site.  The
    density a run then has is N / L^2.  (The source fixes N and varies L.)"""
    if individuals < 1 or not density > 0:
        raise ValueError("need at least one individual and a density above 0")
    side = max(1, round(math.sqrt(individuals / density)))
    while 2 * side * side < individuals:
        side += 1
    return int(side)


def hierarchy_meeting_rate(density: float) -> float:
    """Share of the individuals that share their site with another one, and so
    fight, in a time step of the lattice simulation, for a large lattice with
    ``density`` individuals per site (at most 2).

    Not in the source.  The walk (move to a random neighbouring site unless it
    holds two) leaves every arrangement of the individuals equally likely, so
    a site holds k = 0, 1, 2 individuals with probability proportional to
    z^k / k!, with z fixed by the density; the share is 2 p_2 / density.  It
    is close to the density itself when the density is small.
    """
    rho = float(density)
    if not 0.0 < rho <= 2.0:
        raise ValueError("the density must be above 0 and at most 2")
    if rho == 2.0:
        return 1.0

    def excess(z: float) -> float:
        return (z + z * z) / (1.0 + z + 0.5 * z * z) - rho

    high = 1.0
    while excess(high) < 0.0:
        high *= 2.0
    z = float(optimize.brentq(excess, 0.0, high, xtol=1e-14, rtol=1e-14))
    return float(z * z / (1.0 + z + 0.5 * z * z) / rho)


def _others(individuals: int) -> int:
    if individuals < 2:
        raise ValueError("need at least two individuals")
    return int(individuals) - 1


def hierarchy_mean_field_critical_density(mu: float, eta: float, individuals: int) -> float:
    """Density above which the state without hierarchy (all forces zero) is
    unstable in the mean-field equations: 2 mu / [eta (1 + 1/N)] for N + 1
    individuals (Secs. 3 and 5.1 of the source; mu / eta for two individuals,
    Sec. 4).  Holds for the relaxation mu tanh(F) and for mu F alike (both
    have slope mu at zero).  The lattice simulation does not follow it: for
    eta = 5 and mu = 0.1 the source finds a critical density of about 0.1
    where this gives 0.04."""
    if not eta > 0 or mu < 0:
        raise ValueError("need eta above 0 and mu of at least 0")
    return 2.0 * float(mu) / (float(eta) * (1.0 + 1.0 / _others(individuals)))


def hierarchy_tricritical_eta(individuals: int) -> float:
    """The eta at which the mean-field transition changes its nature,
    2 / (1 + 1/N) for N + 1 individuals: below it the hierarchy appears
    abruptly (subcritical), at and above it continuously (Secs. 3 to 5 of the
    source; 1 for two individuals).  For the relaxation mu tanh(F)."""
    return 2.0 / (1.0 + 1.0 / _others(individuals))


def hierarchy_mean_field_profile(individuals: int, density: float, mu: float) -> Floats:
    """Eq. 17 of the source (and the lines after its Eq. 18) by rank
    i = 0 .. N, for the developed hierarchy of the mean-field equations with
    relaxation mu tanh(F): i/N + mu/(2 rho) for i below N/2 - N mu/(2 rho),
    i/N - mu/(2 rho) for i above N/2 + N mu/(2 rho), and 1/2 between.  Needs
    rho > mu (Eq. 18); for rho <= mu the profile is flat.

    The source calls this the dominance index X and derives it with
    F_i / (rho t) = 2 X_i - 1, which holds for X = D / (D + S) only without
    forgetting.  With forgetting, what the formula gives is
    1/2 + F_i / (2 rho t), the index measured from the growth of the forces
    (confirmed by integrating Eq. 2); the index counted from wins and losses
    is then i/N itself wherever the ranking is strict."""
    n = _others(individuals)
    rho, mu = float(density), float(mu)
    if not rho > 0 or mu < 0:
        raise ValueError("need a density above 0 and mu of at least 0")
    rank = np.arange(n + 1, dtype=np.float64) / n
    shift = mu / (2.0 * rho)
    low = np.minimum(rank + shift, 0.5)
    high = np.maximum(rank - shift, 0.5)
    return np.asarray(np.where(rank < 0.5, low, high), np.float64)


def hierarchy_linear_profile_variance(individuals: int) -> float:
    """The order parameter sigma^2 = sum_i (X_i - 1/2)^2 of the profile that is
    linear in the rank, X_i = i/N for i = 0 .. N, which the source derives as
    the stationary profile without forgetting (mu = 0; Eqs. 4-5):
    (N + 1)(N + 2) / (12 N), about 1/12 per individual."""
    n = _others(individuals)
    return (n + 1.0) * (n + 2.0) / (12.0 * n)


def ant_transition_probabilities(trail: Any, visibility: Any, alpha: float, beta: float,
                                 allowed: Any) -> Floats:
    """Formula 4 of the source: the probabilities with which an ant moves to
    each town, proportional to trail^alpha * visibility^beta over the towns
    ``allowed`` (a mask) and zero for the others.  ``trail`` and
    ``visibility`` are those of the edges from the ant's town."""
    mask = np.asarray(allowed, bool)
    weight = np.where(mask, np.asarray(trail, np.float64) ** float(alpha)
                      * np.asarray(visibility, np.float64) ** float(beta), 0.0)
    total = float(weight.sum())
    if not total > 0.0:
        raise ValueError("no allowed town has a positive weight")
    return np.asarray(weight / total, np.float64)


def ant_repeated_tour_trail(initial: float, rho: float, q: float, ants: int, length: float,
                            cycles: int) -> float:
    """Trail on an edge that every one of ``ants`` ants uses in every cycle, on
    tours of the same ``length``, after ``cycles`` cycles: formula 1 of the
    source summed, rho^k c + (m Q / L)(1 - rho^k) / (1 - rho).  It tends to
    m Q / (L (1 - rho)); an edge no ant uses has rho^k c."""
    if not 0.0 <= rho < 1.0:
        raise ValueError("the trail persistence must be at least 0 and below 1")
    k = int(cycles)
    return float(rho ** k * initial + ants * q / length * (1.0 - rho ** k) / (1.0 - rho))


def ant_grid_shortest_tour(side: int, edge: float = 10.0) -> float:
    """Length of the shortest tour through a ``side`` x ``side`` grid of
    points ``edge`` apart: side^2 * edge for an even side, and
    (side^2 - 1 + sqrt(2)) * edge for an odd side.  These are the "best
    solution" values of Table II of the source (160, 254.1, 360, 494.1, 640
    for sides 4 to 8 and edge 10); the source prints the values, not the
    formula.  Every town needs two edges of length at least ``edge``; with an
    odd number of towns a tour of grid steps alone is impossible (the grid is
    two-coloured), so one diagonal is needed."""
    if side < 2:
        raise ValueError("need a side of at least 2")
    towns = side * side
    return float(towns * edge if side % 2 == 0 else (towns - 1 + math.sqrt(2.0)) * edge)
