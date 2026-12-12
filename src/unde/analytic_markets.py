"""Closed forms for the markets package: contagion through overlapping
portfolios (PM-136; Caccioli, Shrestha, Moore, Farmer), the product space
(PM-226; Hidalgo, Klinger, Barabasi, Hausmann 2007) and the log-periodic
power law (PM-192; Johansen, Ledoit, Sornette 2000).  Equation numbers are
those of the sources.  :mod:`unde.analytic` re-exports the functions.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import poisson

__all__ = ["log_periodic_hazard_constants", "log_periodic_level", "log_periodic_rate",
           "log_periodic_scaling_ratio", "portfolio_branching_number",
           "portfolio_contagion_onset", "portfolio_largest_fatal_overlap", "product_density",
           "product_proximity"]

Arr = NDArray[np.float64]


# ------------------------------------------------- overlapping portfolios
def portfolio_largest_fatal_overlap(bank_degree: int, leverage: float, impact: float) -> int:
    """The largest number l of holders of an asset for which the failure of one
    of them brings down another, when every bank splits the same total equally
    over ``bank_degree`` assets and the two banks share that asset only.

    The failed bank sells the share 1/l of the asset; the other bank loses
    (1 - exp(-impact / l)) / bank_degree of its holdings and fails when that
    exceeds 1 / leverage (the source's Eq. 13), that is when
    l < impact / ln(leverage / (leverage - bank_degree)).  The source's Eq. 19
    prints this bound without the impact constant, which is right for
    impact = 1 only.  Returns 0 when no overlap is fatal (bank_degree >=
    leverage: one asset cannot cost a bank its equity) and 1 when a bank fails
    only if it is the sole holder, which cannot happen to a second bank.
    """
    if bank_degree < 1 or leverage <= 0 or impact < 0:
        raise ValueError("bank_degree must be at least 1, leverage positive and impact non-negative")
    if bank_degree >= leverage or impact == 0:
        return 0
    bound = impact / math.log(leverage / (leverage - bank_degree))
    largest = math.ceil(bound) - 1  # the largest whole number strictly below the bound
    # the bound itself is a tie (loss equal to equity: solvent); guard its rounding
    while largest >= 1 and not 1.0 - math.exp(-impact / largest) > bank_degree / leverage * (1 + 1e-12):
        largest -= 1
    return max(largest, 0)


def portfolio_branching_number(bank_degree: int, crowding: float, leverage: float,
                               impact: float) -> float:
    """Expected number of banks that one failed bank brings down directly, on a
    large random network in which every bank holds ``bank_degree`` assets and
    the number of holders of an asset is Poisson with mean bank_degree x
    crowding (crowding = banks / assets): the source's Eq. 18,

        (k - 1) mu_a P(Poisson(mu_a) <= l* - 2),   mu_a = k x crowding,

    with l* from :func:`portfolio_largest_fatal_overlap`.  Above 1 a failure
    can grow into a cascade that reaches a finite share of all banks; the
    source calls this a sufficient condition, since it leaves out banks
    brought down by two failures together.
    """
    if crowding <= 0:
        raise ValueError("crowding must be positive")
    mean_holders = bank_degree * crowding
    largest = portfolio_largest_fatal_overlap(bank_degree, leverage, impact)
    return float((bank_degree - 1) * mean_holders * poisson.cdf(largest - 2, mean_holders))


def portfolio_contagion_onset(crowding: float) -> float:
    """mu_1 = 1 / sqrt(crowding): the average number of assets per bank at
    which a random bank-asset network gets a giant connected component, the
    lower end of the source's contagion window (Sec. 4.1)."""
    if crowding <= 0:
        raise ValueError("crowding must be positive")
    return 1.0 / math.sqrt(crowding)


# ----------------------------------------------------------- product space
def product_proximity(exports: Any) -> Arr:
    """The proximity of every pair of products from a table that says which
    country exports which product with comparative advantage.

    ``exports[c, i]`` is true when country c has revealed comparative advantage
    in product i.  phi_ij = min{P(i | j), P(j | i)}, the smaller of the two
    conditional probabilities that a country exporting one product also exports
    the other (the source's first equation): the number of countries exporting
    both, over the larger of the two numbers of exporters.  A product nobody
    exports has proximity 0 to everything.  The diagonal is what the formula
    gives: 1 for a product somebody exports.
    """
    x = np.asarray(exports)
    if x.ndim != 2:
        raise ValueError("exports must be a table: one row per country, one column per product")
    x = (x != 0).astype(np.float64)
    both = x.T @ x
    count = np.diag(both)
    larger = np.maximum(count[:, None], count[None, :])
    return np.asarray(np.divide(both, larger, out=np.zeros_like(both), where=larger > 0))


def product_density(proximity: Any, basket: Any) -> Arr:
    """omega_j = sum_i x_i phi_ij / sum_i phi_ij: for every product j, the share
    of the proximity around it that lies with products the country already
    exports (x_i = 1), the source's 'density'.  The sums run over the matrix as
    given; the source does not say whether i = j is included, so put on the
    diagonal what should be counted.  A product with no proximity to anything
    has density 0.
    """
    phi = np.asarray(proximity, np.float64)
    x = (np.asarray(basket) != 0).astype(np.float64)
    if phi.ndim != 2 or phi.shape[0] != phi.shape[1] or x.shape != (phi.shape[0],):
        raise ValueError("proximity must be a square matrix and basket one entry per product")
    total = phi.sum(axis=0)
    return np.asarray(np.divide(x @ phi, total, out=np.zeros_like(total), where=total > 0))


# ------------------------------------------------- log-periodic power law
def log_periodic_level(time: Any, critical_level: float, power_law_amplitude: float,
                       oscillation_amplitude: float, critical_time: float, exponent: float,
                       omega: float, phase: float) -> Arr:
    """y = A + B tau^m + C tau^m cos(omega ln tau + phi), tau = t_c - t (the
    source's Eq. 18 in the constants of its fits).  ``time`` must be before
    the critical time."""
    tau = critical_time - np.asarray(time, np.float64)
    if np.any(tau <= 0):
        raise ValueError("the formula holds before the critical time only")
    power = tau ** exponent
    return np.asarray(critical_level + power * (power_law_amplitude + oscillation_amplitude
                                                * np.cos(omega * np.log(tau) + phase)))


def log_periodic_rate(time: Any, power_law_amplitude: float, oscillation_amplitude: float,
                      critical_time: float, exponent: float, omega: float, phase: float) -> Arr:
    """dy/dt of :func:`log_periodic_level`:
    -tau^(m-1) [B m + C (m cos u - omega sin u)], u = omega ln tau + phi.  When y
    is the logarithm of the price this is kappa times the hazard rate of the
    crash (Eq. 3)."""
    tau = critical_time - np.asarray(time, np.float64)
    if np.any(tau <= 0):
        raise ValueError("the formula holds before the critical time only")
    u = omega * np.log(tau) + phase
    return np.asarray(-tau ** (exponent - 1.0) * (
        power_law_amplitude * exponent
        + oscillation_amplitude * (exponent * np.cos(u) - omega * np.sin(u))))


def log_periodic_scaling_ratio(omega: float) -> float:
    """lambda = exp(2 pi / omega), Eq. 19: the ratio of consecutive intervals
    between local maxima, which shrink geometrically towards the critical time."""
    if not omega > 0:
        raise ValueError("omega must be positive")
    return math.exp(2.0 * math.pi / omega)


def log_periodic_hazard_constants(power_law_amplitude: float, oscillation_amplitude: float,
                                  exponent: float, omega: float, phase: float,
                                  crash_size: float) -> dict[str, float]:
    """The constants of the hazard rate h = B0 tau^(-alpha) + B1 tau^(-alpha)
    cos(omega ln tau + psi) (Eq. 17) whose integral, times the crash size
    kappa, is the logarithm of the price with the given fit constants (Eq. 3):

        alpha = 1 - m,  B0 = -B m / kappa,
        B1 = -C sqrt(m^2 + omega^2) / kappa,  psi = phi + atan2(omega, m).

    This is the exact integral.  The source's Eq. 18 writes the oscillating
    term with the amplitude kappa B1 / beta, which holds for omega much smaller
    than beta only (the rest is absorbed in its fitted constants).  ``positive``
    is 1 when the hazard rate is never negative (|B1| <= B0).
    """
    if not 0 < crash_size < 1:
        raise ValueError("crash_size (kappa) must lie strictly between 0 and 1")
    b0 = -power_law_amplitude * exponent / crash_size
    b1 = -oscillation_amplitude * math.hypot(exponent, omega) / crash_size
    return {"alpha": 1.0 - exponent, "B0": b0, "B1": b1, "psi": phase + math.atan2(omega, exponent),
            "positive": float(abs(b1) <= b0)}
