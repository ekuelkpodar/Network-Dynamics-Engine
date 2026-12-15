"""Closed forms for the patch occupancy model of Levins (1969, PM-160) and the
host-parasite models of Anderson and May (1978, PM-309).
:mod:`unde.analytic` re-exports the functions.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["levins_equilibrium", "levins_occupancy_curve", "macroparasite_coefficients",
           "macroparasite_damping", "macroparasite_equilibrium", "macroparasite_log_potential",
           "macroparasite_moment_factors", "macroparasite_threshold",
           "macroparasite_threshold_as_printed"]

#: the three forms of the equations ("linear": the source's Basic model and
#: model A; "quadratic": model B; "crowding": model C)
VARIANTS = ("linear", "quadratic", "crowding")
#: the three distributions of the parasites among the hosts
DISTRIBUTIONS = ("negative-binomial", "poisson", "positive-binomial")


# ------------------------------------------------------ patch occupancy
def levins_equilibrium(migration: float, extinction: float, sites: float) -> float:
    """Levins's Eq. 2: the number of local populations at which the founding
    of new ones balances extinction, N = T (1 - E/m).  For E >= m the only
    equilibrium is N = 0 ('when E is greater than m the pest cannot persist')
    and 0 is returned.
    """
    if migration <= 0 or extinction >= migration:
        return 0.0
    return sites * (1.0 - extinction / migration)


def levins_occupancy_curve(t: ArrayLike, occupied_0: float, migration: float, extinction: float,
                           sites: float) -> NDArray[np.float64]:
    """The solution of Levins's Eq. 1, dN/dt = m N (1 - N/T) - E N, for
    constant m and E.  It is the source's Eq. 16 (the solution of its Eq. 6,
    which it calls formally identical with Eq. 1) with r = m, k = T, p = E and
    the integrals carried out:

        N(t) = N0 / { e^(-(m-E)t) + N0 (m/T) (1 - e^(-(m-E)t)) / (m - E) },

    and for m = E the limit N(t) = N0 / (1 + N0 m t / T).
    """
    time = np.asarray(t, np.float64)
    g = migration - extinction
    if g == 0.0:
        return np.asarray(occupied_0 / (1.0 + occupied_0 * migration * time / sites))
    decay = np.exp(-g * time)
    return np.asarray(occupied_0 / (decay + occupied_0 * (migration / sites) * (1.0 - decay) / g))


# ---------------------------------------------- host-parasite models
def macroparasite_moment_factors(distribution: str, clumping: float) -> tuple[float, float]:
    """The factors q2 and q3 of the second and third moments of the number i
    of parasites in a host with mean m (the source's Appendix 1):

        E(i^2) = q2 m^2 + m,      E(i^3) = q3 m^3 + 3 q2 m^2 + m.

    Negative binomial with parameter k (Eqs. 1.14a, 1.15): q2 = (k+1)/k,
    q3 = (k+1)(k+2)/k^2.  Poisson (Eqs. 1.9, 1.10): q2 = q3 = 1.  Positive
    binomial with parameter k' (Eqs. 1.4a, 1.5): q2 = (k'-1)/k',
    q3 = (k'-1)(k'-2)/k'^2.
    """
    if distribution == "poisson":
        return 1.0, 1.0
    k = float(clumping)
    if not k > 0:
        raise ValueError("clumping must be greater than 0")
    if distribution == "negative-binomial":
        return (k + 1.0) / k, (k + 1.0) * (k + 2.0) / k ** 2
    if distribution == "positive-binomial":
        return (k - 1.0) / k, (k - 1.0) * (k - 2.0) / k ** 2
    raise ValueError(f"distribution must be one of {DISTRIBUTIONS}")


def macroparasite_coefficients(variant: str, distribution: str, host_birth: float, host_death: float,
                               pathogenicity: float, parasite_death: float,
                               clumping: float = 2.0) -> tuple[float, float, float, float]:
    """The constants c1..c4 of the source's Eqs. 3.1-3.2,

        dH/dt = c1 H - c2 P,      dP/dt = P { lambda H/(H0 + H) - c3 - c4 P/H },

    for the variants ``linear`` (the Basic model and model A) and ``crowding``
    (model C), Eqs. 3.3-3.6: c1 = a - b, c2 = alpha, c3 = b + mu + alpha and
    c4 = alpha q2 (linear) or (alpha + mu) q2 (crowding), with q2 of
    :func:`macroparasite_moment_factors`.  The ``quadratic`` variant (model B)
    does not have this form and raises ``ValueError``.
    """
    if variant not in ("linear", "crowding"):
        raise ValueError("only the linear and crowding forms have the shape of Eqs. 3.1-3.2")
    q2, _q3 = macroparasite_moment_factors(distribution, clumping)
    c4 = (pathogenicity if variant == "linear" else pathogenicity + parasite_death) * q2
    return host_birth - host_death, pathogenicity, host_death + parasite_death + pathogenicity, c4


def _burden_and_level(variant: str, distribution: str, host_birth: float, host_death: float,
                      pathogenicity: float, parasite_death: float, clumping: float) -> tuple[float, float]:
    """The mean burden m* at equilibrium and the value that lambda H/(H0 + H)
    takes there (the level that lambda must exceed)."""
    growth = host_birth - host_death
    if not growth > 0 or not pathogenicity > 0:
        raise ValueError("an equilibrium with parasites needs host_birth > host_death and pathogenicity > 0")
    q2, _q3 = macroparasite_moment_factors(distribution, clumping)
    if variant == "quadratic":
        k = float(clumping)
        if q2 == 0.0:  # positive binomial with k' = 1: E(i^2) = m
            burden = growth / pathogenicity
        else:  # Eq. 3.24, the positive root of alpha q2 m^2 + alpha m - (a - b) = 0
            inside = 1.0 + 4.0 * growth * q2 / pathogenicity
            if inside < 0:
                raise ValueError("no equilibrium: Eq. 3.24 has no real root")
            burden = (math.sqrt(inside) - 1.0) / (2.0 * q2)
        # Eq. 3.26 (for the Poisson distribution its limit k -> infinity)
        extra, slope = ((0.0, 2.0) if distribution == "poisson" else
                        (2.0 * growth / k, (2.0 * k + 1.0) / k) if distribution == "negative-binomial" else
                        (-2.0 * growth / k, (2.0 * k - 1.0) / k))
        return burden, parasite_death + host_birth + pathogenicity + extra + slope * pathogenicity * burden
    c1, c2, c3, c4 = macroparasite_coefficients(variant, distribution, host_birth, host_death,
                                                pathogenicity, parasite_death, clumping)
    return c1 / c2, c3 + c1 * c4 / c2  # Eqs. 3.7 and 3.9


def macroparasite_threshold(variant: str, distribution: str, host_birth: float, host_death: float,
                            pathogenicity: float, parasite_death: float, clumping: float = 2.0) -> float:
    """The value that the parasite's birth rate lambda must exceed for the
    parasite to regulate the host: c3 + c1 c4/c2 (the source's Eq. 3.9) for
    the linear and crowding variants, and zeta of Eq. 3.26 for the quadratic
    variant (Eq. 3.27).

    For model A (linear, negative binomial) this is
    mu + b + alpha + (a - b)(k + 1)/k.  Eq. 16 of the main text prints
    mu + a + alpha + (a - b)(k + 1)/k instead (see
    :func:`macroparasite_threshold_as_printed`); it is the appendix that
    follows from Eqs. 7 and 13 and that agrees with the source's Figs. 4 and 5.
    """
    return _burden_and_level(variant, distribution, host_birth, host_death, pathogenicity,
                             parasite_death, clumping)[1]


def macroparasite_threshold_as_printed(host_birth: float, host_death: float, pathogenicity: float,
                                       parasite_death: float, clumping: float) -> float:
    """The right-hand side of the source's Eq. 16 exactly as printed in the
    main text, mu + a + alpha + (a - b)(k + 1)/k.  It is larger by a - b than
    what Eqs. 7 and 13 give; kept only to show the misprint.
    """
    return (parasite_death + host_birth + pathogenicity
            + (host_birth - host_death) * (clumping + 1.0) / clumping)


def macroparasite_equilibrium(variant: str, distribution: str, host_birth: float, host_death: float,
                              pathogenicity: float, parasite_birth: float, parasite_death: float,
                              transmission: float, clumping: float = 2.0) -> tuple[float, float] | None:
    """The equilibrium (H*, P*) with parasites, or ``None`` when the parasite
    cannot regulate the host (lambda not above the threshold) or the host does
    not grow on its own (a <= b).

    P*/H* = (a - b)/alpha (Eqs. 10 and 3.7; Eq. 3.24 for the quadratic
    variant) and H* = H0 z/(lambda - z) with z the threshold of
    :func:`macroparasite_threshold` (Eqs. 11, 3.8 and 3.25).
    """
    try:
        burden, level = _burden_and_level(variant, distribution, host_birth, host_death,
                                          pathogenicity, parasite_death, clumping)
    except ValueError:
        return None
    if not parasite_birth > level or level <= 0 or burden <= 0:
        return None
    hosts = transmission * level / (parasite_birth - level)
    return hosts, burden * hosts


def macroparasite_log_potential(hosts: ArrayLike, parasites: ArrayLike, c1: float, c2: float, c3: float,
                                c4: float, parasite_birth: float, transmission: float) -> NDArray[np.float64]:
    """The logarithm of the source's potential for Eqs. 3.1-3.2 (Appendix 3;
    Eq. 2.1 of Appendix 2 is the case c4 = c2):

        ln V = c2 P/H + lambda ln(H0 + H) - c1 ln P + (c1 - c3 - c1 c4/c2) ln H.

    Along a solution d(ln V)/dt = (c2 - c4)(c1 - c2 P/H)^2 / c2: constant for
    c4 = c2 (the Basic model's closed cycles), falling for c4 > c2 (damped),
    rising for c4 < c2.  (The source prints this expression as dV/dt; by its
    own definition of V it is dV/dt divided by V, which has the same sign.)
    """
    h, p = np.asarray(hosts, np.float64), np.asarray(parasites, np.float64)
    return np.asarray(c2 * p / h + parasite_birth * np.log(transmission + h) - c1 * np.log(p)
                      + (c1 - c3 - c1 * c4 / c2) * np.log(h))


def macroparasite_damping(variant: str, distribution: str, host_birth: float, host_death: float,
                          pathogenicity: float, parasite_birth: float, parasite_death: float,
                          transmission: float, clumping: float = 2.0) -> tuple[float, float]:
    """The coefficients (A, B) of the source's eigenvalue equation
    Lambda^2 + A Lambda + B = 0 (Eq. 3.13) at the equilibrium: disturbances
    die out when A > 0 and B > 0.

    Linear and crowding variants (Eqs. 3.14-3.15): A = (c1/c2)(c4 - c2),
    B = c1 lambda H0 H*/(H0 + H*)^2.  Quadratic variant (Eqs. 3.28-3.29, for
    the negative binomial; the other distributions by k -> infinity and
    k -> -k' as the source directs): A = alpha m* {k(2k + 3) + 4(k + 1) m*}/k^2,
    B = alpha {1 + 2 m* (k + 1)/k} lambda H0 P*/(H0 + H*)^2.
    Raises ``ValueError`` when there is no equilibrium.
    """
    point = macroparasite_equilibrium(variant, distribution, host_birth, host_death, pathogenicity,
                                      parasite_birth, parasite_death, transmission, clumping)
    if point is None:
        raise ValueError("no equilibrium with parasites for these parameters")
    hosts, parasites = point
    slope = parasite_birth * transmission / (transmission + hosts) ** 2
    if variant == "quadratic":
        m = parasites / hosts
        q2, _q3 = macroparasite_moment_factors(distribution, clumping)
        k = float(clumping) * (-1.0 if distribution == "positive-binomial" else 1.0)
        first = (2.0 * m if distribution == "poisson" else
                 m * (k * (2.0 * k + 3.0) + 4.0 * (k + 1.0) * m) / k ** 2)
        return pathogenicity * first, pathogenicity * (1.0 + 2.0 * m * q2) * slope * parasites
    c1, c2, _c3, c4 = macroparasite_coefficients(variant, distribution, host_birth, host_death,
                                                 pathogenicity, parasite_death, clumping)
    return (c1 / c2) * (c4 - c2), c1 * slope * hosts
