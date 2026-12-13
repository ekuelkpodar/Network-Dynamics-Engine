"""Closed forms for the language competition of Abrams and Strogatz (2003,
PM-175), the SIWR epidemic with a water reservoir of Tien and Earn (2010,
PM-267) and the mutualistic community of Bastolla et al. (2009, PM-201).
:mod:`unde.analytic` re-exports the functions.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

__all__ = ["language_logistic", "language_tipping_point", "mean_field_competition",
           "mutualism_effective_competition", "mutualism_ratio", "mutualism_weak_fixed_point",
           "mutualism_weak_threshold", "nestedness", "siwr_endemic_state", "siwr_final_size",
           "siwr_growth_rate", "siwr_r0", "siwr_r0_from_growth"]

Matrix = NDArray[np.float64]


# ------------------------------------------------- language competition
def language_tipping_point(status: float, exponent: float) -> float:
    """The interior fixed point x* of Abrams and Strogatz's Eq. 1 with their
    transition functions P_yx = c x^a s and P_xy = c (1 - x)^a (1 - s):

        s x*^(a-1) = (1 - s) (1 - x*)^(a-1),   x* = r / (1 + r),   r = ((1 - s)/s)^(1/(a - 1)).

    The source states that the equation has three fixed points of which only
    x = 0 and x = 1 are stable; the formula for the third is own algebra from
    its equation.  For a > 1 (the source finds a = 1.31 +- 0.25) x* is
    unstable: language X dies out when it starts below x* and takes over when
    it starts above.  For a < 1 the same point is stable (own algebra; outside
    the source's fitted range).  Raises ``ValueError`` for a = 1, where there
    is no isolated interior fixed point, and for s = 0 or s = 1.
    """
    if not 0.0 < status < 1.0:
        raise ValueError("the status must lie strictly between 0 and 1")
    if exponent == 1.0:
        raise ValueError("no isolated interior fixed point for a = 1")
    log_r = math.log((1.0 - status) / status) / (exponent - 1.0)
    # r / (1 + r) written so that a very large r does not overflow
    return 1.0 / (1.0 + math.exp(-log_r))


def language_logistic(t: ArrayLike, x0: float, rate: float, status: float) -> NDArray[np.float64]:
    """The solution of Abrams and Strogatz's Eq. 1 for the exponent a = 1,
    where it is dx/dt = c (2 s - 1) x (1 - x):

        x(t) = x0 e^(kt) / (1 - x0 + x0 e^(kt)),   k = c (2 s - 1).

    Own algebra (the logistic equation); the source does not treat a = 1.
    """
    k = rate * (2.0 * status - 1.0)
    time = np.asarray(t, np.float64)
    return np.asarray(x0 / (x0 + (1.0 - x0) * np.exp(-k * time)))


# ---------------------------------------------------------------- SIWR
def siwr_r0(person_rate: float, water_rate: float, recovery_rate: float, birth_rate: float = 0.0) -> float:
    """R0 = (beta_I + beta_W) / (gamma + mu) (Tien and Earn 2010, Eq. 7)."""
    return (person_rate + water_rate) / (recovery_rate + birth_rate)


def siwr_growth_rate(person_rate: float, water_rate: float, recovery_rate: float, decay_rate: float,
                     birth_rate: float = 0.0) -> float:
    """The initial growth rate of an outbreak, the dominant eigenvalue at the
    disease-free state (Tien and Earn 2010, Eqs. 9-10):

        lambda = [l - xi + sqrt((l + xi)^2 + 4 xi beta_W)] / 2,   l = beta_I - (gamma + mu).
    """
    l_tilde = person_rate - (recovery_rate + birth_rate)
    return 0.5 * (l_tilde - decay_rate + math.sqrt((l_tilde + decay_rate) ** 2 + 4.0 * decay_rate * water_rate))


def siwr_r0_from_growth(growth_rate: float, person_rate: float, recovery_rate: float, decay_rate: float,
                        birth_rate: float = 0.0) -> float:
    """R0 = 1 + T_I lambda [1 + T_W (lambda - l)], with T_I = 1/(gamma + mu),
    T_W = 1/xi and l = beta_I - (gamma + mu) (Tien and Earn 2010, Eq. 12): the
    basic reproductive number that goes with an observed growth rate."""
    t_i, t_w = 1.0 / (recovery_rate + birth_rate), 1.0 / decay_rate
    l_tilde = person_rate - (recovery_rate + birth_rate)
    return 1.0 + t_i * growth_rate * (1.0 + t_w * (growth_rate - l_tilde))


def siwr_endemic_state(person_rate: float, water_rate: float, recovery_rate: float,
                       birth_rate: float) -> tuple[float, float, float]:
    """The endemic state (s*, i*, w*) = (1/R0, mu (1 - s*)/(gamma + mu), i*)
    (Tien and Earn 2010, Eq. 8), which exists for R0 > 1 and mu > 0 and is then
    reached from every state with infection (their Proposition 3)."""
    r0 = siwr_r0(person_rate, water_rate, recovery_rate, birth_rate)
    if not (r0 > 1.0 and birth_rate > 0.0):
        raise ValueError("the endemic state exists for R0 > 1 and a birth rate above 0")
    s = 1.0 / r0
    i = birth_rate * (1.0 - s) / (recovery_rate + birth_rate)
    return s, i, i


def siwr_final_size(r0: float, susceptible_0: float = 1.0, recovered_0: float = 0.0,
                    water_term: float = 0.0) -> float:
    """The recovered share at the end of an outbreak without births and deaths.

    Along a solution with mu = 0 the quantity log s + R0 r - (beta_W/xi) w is
    constant (Tien and Earn 2010, proof of Proposition 4), and i and w end at
    0, so the final recovered share r solves

        log(1 - r) + R0 (r - r0) + (beta_W / xi) w0 = log s0.

    ``water_term`` is (beta_W / xi) w0.  With s0 -> 1, r0 = 0 and w0 = 0 this
    is the final-size relation Z = 1 - exp(-R0 Z) (their Eq. 27), and with
    s0 -> 1 and water at the start their Eq. 28.  Returns the largest root; 0
    when there is none above 0 (R0 <= 1 with nobody infected).
    """
    if not 0.0 < susceptible_0 <= 1.0:
        raise ValueError("the initial susceptible share must lie in (0, 1]")

    def gap(r: float) -> float:
        return math.log1p(-r) + r0 * (r - recovered_0) + water_term - math.log(susceptible_0)

    low = recovered_0
    top = 1.0 - 1e-15
    # the left side rises from r0 to 1 - 1/R0 and falls after it
    peak = max(low, 1.0 - 1.0 / r0) if r0 > 1.0 else low
    if gap(peak) <= 0.0:
        return low
    return float(brentq(gap, peak, top, xtol=1e-15, rtol=1e-14))


# ----------------------------------------------- mutualistic community
def mean_field_competition(size: int, strength: float, rho: float) -> Matrix:
    """The competition matrix of mean-field type, beta_ij = beta0 (rho + (1 - rho) delta_ij)
    (Bastolla et al. 2009, Supplementary Information, Section 2)."""
    return np.asarray(strength * (rho * np.ones((size, size)) + (1.0 - rho) * np.eye(size)))


def mutualism_effective_competition(beta_own: ArrayLike, beta_other: ArrayLike, gamma_own: ArrayLike,
                                    gamma_other: ArrayLike, growth_own: ArrayLike,
                                    growth_other: ArrayLike) -> tuple[Matrix, NDArray[np.float64]]:
    """The effective competition matrix and the effective productivity of one
    group of species at zero order in the handling time (Bastolla et al. 2009,
    Supplementary Eqs. 4-5):

        C = beta_own - gamma_own beta_other^-1 gamma_other,
        p = alpha_own + gamma_own beta_other^-1 alpha_other.

    ``gamma_own[i, k]`` is the benefit of species k of the other group to
    species i of this group, ``gamma_other[k, i]`` the benefit of i to k.
    """
    b_own, b_other = np.asarray(beta_own, np.float64), np.asarray(beta_other, np.float64)
    g_own, g_other = np.asarray(gamma_own, np.float64), np.asarray(gamma_other, np.float64)
    c = b_own - g_own @ np.linalg.solve(b_other, g_other)
    p = np.asarray(growth_own, np.float64) + g_own @ np.linalg.solve(b_other, np.asarray(growth_other, np.float64))
    return np.asarray(c), np.asarray(p)


def mutualism_weak_fixed_point(beta_plants: ArrayLike, beta_animals: ArrayLike, gamma_plants: ArrayLike,
                               gamma_animals: ArrayLike, growth_plants: ArrayLike,
                               growth_animals: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The fixed point with every species present for a handling time of 0:
    plants solve C N = p (Bastolla et al. 2009, Supplementary Eq. 3 with Eqs.
    4-5) and the animals follow from their own equations,
    N_A = beta_A^-1 (alpha_A + gamma_A N_P).  For a handling time of 0 this is
    exact; for a small handling time it is the source's weak-mutualism
    solution at zero order.  The point is meaningful only when every abundance
    is positive, and it is stable exactly when, in addition, the effective
    competition matrix is positive definite (Supplementary Section 2.2).
    """
    c, p = mutualism_effective_competition(beta_plants, beta_animals, gamma_plants, gamma_animals,
                                           growth_plants, growth_animals)
    plants = np.linalg.solve(c, p)
    animals = np.linalg.solve(np.asarray(beta_animals, np.float64),
                              np.asarray(growth_animals, np.float64)
                              + np.asarray(gamma_animals, np.float64) @ plants)
    return np.asarray(plants), np.asarray(animals)


def mutualism_weak_threshold(competition_plants: float, competition_animals: float, rho_plants: float,
                             rho_animals: float, n_plants: int, n_animals: int) -> float:
    """The largest product gamma_P gamma_A of the two mutualistic strengths for
    which the weak-mutualism fixed point of a fully connected community is
    stable (Bastolla et al. 2009, Supplementary Eq. 9):

        beta_P beta_A (rho_A + (1 - rho_A)/S_A) (rho_P + (1 - rho_P)/S_P).

    Above it the community is in the strong-mutualism regime (Supplementary
    Eq. 10), with abundances of the order of 1/(h gamma).
    """
    return (competition_plants * competition_animals
            * (rho_animals + (1.0 - rho_animals) / n_animals)
            * (rho_plants + (1.0 - rho_plants) / n_plants))


def mutualism_ratio(competition_plants: float, competition_animals: float, rho_plants: float,
                    rho_animals: float, mutualism_plants: float, mutualism_animals: float) -> float:
    """The mutualism-to-competition ratio R = gamma_P gamma_A /
    [beta_P beta_A (1 - rho_P)(1 - rho_A)] (Bastolla et al. 2009, Supplementary Eq. 23)."""
    return (mutualism_plants * mutualism_animals
            / (competition_plants * competition_animals * (1.0 - rho_plants) * (1.0 - rho_animals)))


def nestedness(links: ArrayLike) -> float:
    """The nestedness of the rows of a 0/1 interaction matrix (Bastolla et al.
    2009, Methods): the number of partners shared by two rows, summed over all
    pairs of rows, divided by the sum of the smaller of their two numbers of
    partners.  1 when the partners of every row are a subset of those of every
    row with more partners, 0 when no two rows share a partner.  Give the
    transposed matrix for the nestedness of the other group.
    """
    g = (np.asarray(links, np.float64) != 0).astype(np.float64)
    shared = g @ g.T
    degree = np.diag(shared)
    upper = np.triu_indices(g.shape[0], k=1)
    smallest = np.minimum.outer(degree, degree)[upper].sum()
    if smallest == 0:
        raise ValueError("nestedness is not defined: no two rows both have partners")
    return float(shared[upper].sum() / smallest)
