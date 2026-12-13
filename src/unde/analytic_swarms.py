"""Closed forms for Cucker-Smale flocking (PM-118) and the burglary model of
repeat victimization (PM-261).  Each function says which statement of the
model's source it is, or that it is a calculation made here.
:mod:`unde.analytic` re-exports them.
"""

from __future__ import annotations

import math

__all__ = ["burglary_equilibrium_attractiveness", "burglary_equilibrium_burglars",
           "burglary_fastest_wavenumber_squared", "burglary_hotspot_eta_limit",
           "burglary_hotspot_spacing", "burglary_hotspots_grow", "flock_discrete_coupling_limit", "flock_pair_final_separation",
           "flock_period_two_half_distance", "flock_position_bound", "flock_velocity_decay_rate"]


# ---------------------------------------------------------- Cucker-Smale
def flock_position_bound(gamma0: float, lambda0: float, k: int, coupling: float, sigma: float,
                         beta: float) -> float:
    """B0 of Theorem 2 of Cucker & Smale (2007): in continuous time the position
    spread Gamma(t) = (1/2) sum_{i != j} |x_i - x_j|^2 stays at or below B0 for
    all t, given the initial spreads Gamma0 (positions) and Lambda0
    (velocities) of k birds.

    * beta < 1/2 (always):  B0 = max{(16 Lambda0 / (nu K)^2)^(1/(1 - 2 beta)),
      2 (2 Gamma0 + sigma^2)} - sigma^2
    * beta = 1/2, if Lambda0 < (nu K)^2 / 8:
      B0 = (2 Gamma0 + sigma^2) / (1 - 8 Lambda0 / (nu K)^2) - sigma^2
    * beta > 1/2, if the condition iii) of the theorem holds:
      B0 = ((nu K)^2 / (8 alpha Lambda0))^(1/(alpha - 1)) - sigma^2, alpha = 2 beta

    with nu = 1/(3k), the value the source's Lemma 1 guarantees.  Returns
    infinity when the theorem's condition is not met (the theorem then says
    nothing).  The bound is far from tight.
    """
    nu_k = coupling / (3.0 * k)
    s2 = sigma * sigma
    if lambda0 <= 0.0:
        return gamma0  # all velocities equal: nothing moves relative to anything else
    if beta < 0.5:
        first = float((16.0 * lambda0 / nu_k ** 2) ** (1.0 / (1.0 - 2.0 * beta)))
        return max(first, 2.0 * (2.0 * gamma0 + s2)) - s2
    if beta == 0.5:
        slack = 1.0 - 8.0 * lambda0 / nu_k ** 2
        return (2.0 * gamma0 + s2) / slack - s2 if slack > 0.0 else math.inf
    alpha = 2.0 * beta
    a, b = 8.0 * lambda0 / nu_k ** 2, 2.0 * gamma0 + s2
    lhs = ((1.0 / alpha) ** (1.0 / (alpha - 1.0)) - (1.0 / alpha) ** (alpha / (alpha - 1.0))) \
        * (1.0 / a) ** (1.0 / (alpha - 1.0))
    if not lhs > b:
        return math.inf
    return float((1.0 / (alpha * a)) ** (1.0 / (alpha - 1.0))) - s2


def flock_velocity_decay_rate(position_bound: float, k: int, coupling: float, sigma: float,
                              beta: float) -> float:
    """The rate c of the source's Eq. 12: the velocity spread obeys
    Lambda(t) <= Lambda0 exp(-c t) with c = nu K / (sigma^2 + B0)^beta,
    nu = 1/(3k) and B0 the bound of :func:`flock_position_bound` (0 when that
    bound is infinite)."""
    if math.isinf(position_bound):
        return 0.0
    return float(coupling / (3.0 * k) / (sigma * sigma + position_bound) ** beta)


def flock_discrete_coupling_limit(k: int, sigma: float, beta: float) -> float:
    """The coupling below which Theorem 3 of the source applies to the map of
    Eq. 4: K < sigma^(2 beta) / ((k - 1) sqrt(k)).  Above it the map need not
    converge (the source's Example 1)."""
    return float(sigma ** (2.0 * beta)) / ((k - 1) * math.sqrt(k))


def flock_period_two_half_distance(coupling: float, sigma: float, beta: float) -> float:
    """Half the distance of two birds on a line for which the weight between
    them is exactly 1: gamma with K / (sigma^2 + (2 gamma)^2)^beta = 1.

    Started at x = (-gamma, gamma) with v = (2 gamma, -2 gamma) and dt = 1, the
    map of Eq. 4 swaps the two birds and their velocities for ever: the state
    has period 2 and the velocities never converge.  This is the source's
    Example 1; the source prints gamma = (K^(1/beta) - sigma^2) / 2 with the
    weight K / (sigma^2 + 2 gamma)^beta, which is the weight of Eq. 3 only for
    gamma = 1/2 (the squared distance of the two birds is 4 gamma^2, not
    2 gamma).  Needs beta > 0 and K > sigma^(2 beta).
    """
    if not beta > 0.0 or not coupling > sigma ** (2.0 * beta):
        raise ValueError("needs beta > 0 and K > sigma^(2 beta)")
    return 0.5 * math.sqrt(coupling ** (1.0 / beta) - sigma * sigma)


def flock_pair_final_separation(x0: float, v0: float, coupling: float, sigma: float,
                                beta: float) -> float:
    """Final separation of two birds on a line in continuous time (Eq. 5), for
    beta = 1/2 or beta = 1, or infinity if they fly apart.  Exact; a
    calculation made here, not in the source (whose Section IV treats a
    slightly different pair of equations).

    With x = x_1 - x_2 >= 0 and v = v_1 - v_2 > 0, Eq. 5 gives
    dv/dx = -2K / (sigma^2 + x^2)^beta, so v(x) = v0 - 2K [F(x) - F(x0)] with
    F the antiderivative: asinh(x / sigma) for beta = 1/2 and
    atan(x / sigma) / sigma for beta = 1.  The birds settle where v = 0.  For
    beta = 1/2 that always happens; for beta = 1 only if
    v0 < (2K / sigma) (pi/2 - atan(x0 / sigma)).
    """
    if x0 < 0.0 or v0 < 0.0:
        raise ValueError("x0 and v0 must not be negative (number the birds accordingly)")
    if beta == 0.5:
        return sigma * math.sinh(math.asinh(x0 / sigma) + v0 / (2.0 * coupling))
    if beta == 1.0:
        angle = math.atan(x0 / sigma) + v0 * sigma / (2.0 * coupling)
        return sigma * math.tan(angle) if angle < 0.5 * math.pi else math.inf
    raise ValueError("closed form available for beta = 1/2 and beta = 1 only")


# ------------------------------------------------------------- burglary
def burglary_equilibrium_attractiveness(theta: float, rate: float, omega: float) -> float:
    """Dynamic attractiveness of the homogeneous equilibrium,
    B = theta Gamma / omega (Short et al. 2008, Eq. 2.10).  In a steady state it
    is also the average of B over the houses whether or not there are
    hotspots (the source's remark after Eq. 3.5)."""
    return theta * rate / omega


def burglary_equilibrium_burglars(theta: float, rate: float, omega: float, a0: float,
                                  time_step: float) -> float:
    """Mean number of burglars per house in the homogeneous equilibrium,
    n = Gamma dt / (1 - exp(-A dt)) with A = A0 + theta Gamma / omega (Eq. 2.10)."""
    a = a0 + burglary_equilibrium_attractiveness(theta, rate, omega)
    return rate * time_step / -math.expm1(-a * time_step)


def _dimensionless(theta: float, rate: float, omega: float, a0: float) -> tuple[float, float]:
    """(A, rho) of Eq. 3.14 in the units of Eq. 3.8: A = (A0 + B) / omega with
    B = theta Gamma / omega, and rho = B / A (both divided by omega)."""
    b = theta * rate / omega ** 2
    a = a0 / omega + b
    return a, b / a


def burglary_hotspots_grow(eta: float, theta: float, rate: float, omega: float, a0: float) -> bool:
    """Whether the homogeneous state of the continuum limit is linearly
    unstable, Eq. 3.19: 3 rho - eta A - 1 > 2 sqrt(eta A), with A and rho the
    dimensionless equilibrium values of Eq. 3.14."""
    a, rho = _dimensionless(theta, rate, omega, a0)
    return 3.0 * rho - eta * a - 1.0 > 2.0 * math.sqrt(eta * a)


def burglary_hotspot_eta_limit(theta: float, rate: float, omega: float, a0: float) -> float:
    """The eta below which the homogeneous state is unstable, Eq. 3.21:
    eta < (3 rho + 1 - sqrt(12 rho)) / A.  Zero when no eta gives an instability
    (Eq. 3.20: that needs B > A0 / 2 in the dimensionless units)."""
    a, rho = _dimensionless(theta, rate, omega, a0)
    if not theta * rate / omega ** 2 > 0.5 * a0 / omega:
        return 0.0
    return (3.0 * rho + 1.0 - math.sqrt(12.0 * rho)) / a


def burglary_fastest_wavenumber_squared(eta: float, theta: float, rate: float, omega: float,
                                        a0: float) -> float:
    """|k*|^2 of the fastest-growing perturbation of the homogeneous state of
    the continuum limit, Eq. 3.23:

        |k*|^2 = (1 - A)/(1 - eta) - rho (5 - eta)/(1 - eta)^2
                 + sqrt(eta (1 + eta)^2 rho [(A (3 - eta) - 2)(1 - eta) + 2 rho (3 - eta)])
                   / (eta (1 - eta)^2),

    with A and rho the dimensionless equilibrium values of Eq. 3.14.  In the
    units of Eq. 3.8.  Zero if no perturbation grows (Eq. 3.19 fails)."""
    if not burglary_hotspots_grow(eta, theta, rate, omega, a0):
        return 0.0
    a, rho = _dimensionless(theta, rate, omega, a0)
    inner = eta * (1.0 + eta) ** 2 * rho * ((a * (3.0 - eta) - 2.0) * (1.0 - eta)
                                            + 2.0 * rho * (3.0 - eta))
    return ((1.0 - a) / (1.0 - eta) - rho * (5.0 - eta) / (1.0 - eta) ** 2
            + math.sqrt(inner) / (eta * (1.0 - eta) ** 2))


def burglary_hotspot_spacing(eta: float, theta: float, rate: float, omega: float, a0: float,
                             time_step: float, z: int = 4) -> float:
    """Predicted distance between hotspots in lattice spacings,
    lambda* = 2 pi / |k*| (the source's Fig. 6), converted from the units of
    Eq. 3.8, in which one lattice spacing has length sqrt(z omega dt).
    Infinite if no perturbation grows."""
    k2 = burglary_fastest_wavenumber_squared(eta, theta, rate, omega, a0)
    if k2 <= 0.0:
        return math.inf
    return 2.0 * math.pi / math.sqrt(k2 * z * omega * time_step)
