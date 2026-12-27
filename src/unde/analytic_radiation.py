"""Closed-form results of the radiation model of mobility (PM-577).

F. Simini, M. C. Gonzalez, A. Maritan and A.-L. Barabasi, 'A universal
model for mobility and migration patterns', Nature 484 (2012) 96-100
(arXiv:1111.0586).  ``m`` is the population of the origin, ``n`` that of
the destination and ``s`` the population of everything closer to the
origin than the destination, origin and destination excluded.
"""

from __future__ import annotations

import math

__all__ = [
    "gravity_flux",
    "radiation_flux",
    "radiation_probability",
    "radiation_saturation",
    "radiation_stay_probability",
    "radiation_uniform_exponent",
]


def radiation_probability(m: float, n: float, s: float) -> float:
    """Chance that one job seeker from the origin ends up at the destination:
    m n / ((m + s)(m + n + s)), the source's Eq. 2 divided by T_i.

    It is the chance that the best of the m + s offers nearer than the
    destination is at home, less the chance that the best of the m + s + n
    offers out to and including the destination is at home."""
    if m <= 0.0 or n < 0.0 or s < 0.0:
        raise ValueError("populations must be non-negative and the origin's positive")
    return m * n / ((m + s) * (m + n + s))


def radiation_flux(m: float, n: float, s: float, total: float) -> float:
    """Eq. 2: the average number T_ij of the origin's T_i = ``total``
    commuters who work at the destination."""
    return total * radiation_probability(m, n, s)


def radiation_stay_probability(m: float, population: float) -> float:
    """Chance that no job anywhere beats the best one at home, m / M, for an
    origin of population m in a system of total population M (origin
    included).  Eq. 2 summed over every destination is 1 - m / M."""
    if not 0.0 < m <= population:
        raise ValueError("the origin's population must be positive and at most the total")
    return m / population


def radiation_saturation(m: float, s: float, total: float) -> float:
    """The limit of Eq. 2 as the destination's population goes to infinity,
    T_i m / (m + s): the flux can never exceed what leaves the origin, which
    is the source's answer to the divergence of the gravity law (its point
    v)."""
    return total * m / (m + s)


def radiation_uniform_exponent() -> float:
    """Exponent of distance in Eq. 2 for a uniform population density: s
    grows as r^2, so T_ij falls as r^-4 at large distance, the gravity law
    with f(r) = r^gamma, gamma = 4 and alpha + beta = 1 (main text after
    Eq. 2)."""
    return -4.0


def gravity_flux(m: float, n: float, r: float, alpha: float = 1.0, beta: float = 1.0,
                 gamma: float = 2.0, constant: float = 1.0) -> float:
    """The gravity law of Eq. 1 with f(r) = r^gamma: C m^alpha n^beta / r^gamma.
    It grows without bound with n, which Eq. 2 does not."""
    if r <= 0.0:
        raise ValueError("the distance must be positive")
    return constant * m ** alpha * n ** beta / r ** gamma if math.isfinite(r) else 0.0
