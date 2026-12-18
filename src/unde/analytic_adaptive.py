"""Adaptive contact behaviour in an epidemic (E. P. Fenichel, C. Castillo-
Chavez, M. G. Ceddia, G. Chowell, P. A. Gonzalez Parra, G. J. Hickling,
G. Holloway, R. Horan, B. Morin, C. Perrings, M. Springborn, L. Velazquez
and C. Villalobos, 'Adaptive human behavior in epidemiological models',
PNAS 108 (2011); results for PM-446).

Daily SIR with conditional proportional mixing: a susceptible who makes
C^s contacts is infected with probability P_i = 1 - exp(-beta I C^s C^i /
(S C^s* + I C^i + Z C^z)) (Eq. 5); infected recover with P_z = 1 - e^(-v).
Utility u_h = (b_h C - C^2)^gamma - a_h; infected and recovered choose
C^h = b_h/2, and a_i makes the infected's utility zero.  A susceptible
chooses C^s by backward induction over a planning horizon of tau days
(Eq. 6), expecting S, I and Z to stay at today's values, with the value
of becoming infected given by Eq. 8; all susceptibles choose alike, so
C^s* = C^s.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

__all__ = [
    "adaptive_infected_value",
    "adaptive_infection_probability",
    "adaptive_susceptible_contacts",
    "adaptive_utility",
]


def adaptive_utility(c: float, b: float, gamma: float, a: float = 0.0) -> float:
    """u = (b C - C^2)^gamma - a."""
    return float(max(b * c - c * c, 0.0) ** gamma - a)


def adaptive_infection_probability(c: float, c_star: float, s: float, i: float, z: float,
                                   c_i: float, c_z: float, beta: float) -> float:
    """Eq. 5: P_i = 1 - exp(-beta I C C^i / (S C* + I C^i + Z C^z))."""
    d = s * c_star + i * c_i + z * c_z
    return 0.0 if d <= 0 else float(-math.expm1(-beta * i * c * c_i / d))


def adaptive_infected_value(days: int, u_z: float, discount: float, recovery: float) -> float:
    """Eq. 8 over ``days`` days: u(z, C^z) sum_(j=1..days) delta^j (1 - (1 - P_z)^j), the expected
    discounted utility of someone infected now (zero while ill, u_z once recovered)."""
    if days <= 0:
        return 0.0
    j = np.arange(1, days + 1)
    return float(u_z * np.sum(discount**j * (1.0 - (1.0 - recovery) ** j)))


def adaptive_susceptible_contacts(s: float, i: float, z: float, *, b_s: float, b_i: float, b_z: float,
                                  gamma: float, discount: float, beta: float, v: float, horizon: int,
                                  tol: float = 1e-10) -> float:
    """Today's contacts of a susceptible (Eqs. 6-8): backward induction from day ``horizon`` to today
    with S, I, Z held at today's values; at each day the first-order condition (Eq. 7) is solved
    for C with the others' C* fixed, and C* = C is found by damped iteration."""
    c_i, c_z = b_i / 2.0, b_z / 2.0
    p_z = -math.expm1(-v)
    u_z = adaptive_utility(c_z, b_z, gamma)
    cmax = b_s / 2.0
    if i <= 0:
        return cmax
    v_s_next = 0.0
    c_now = cmax
    for t in range(horizon, -1, -1):
        v_i_next = adaptive_infected_value(horizon - t, u_z, discount, p_z)
        gap = v_s_next - v_i_next
        c_star = cmax
        for _ in range(200):
            d = s * c_star + i * c_i + z * c_z
            k = beta * i * c_i / d

            def foc(c: float, k: float = k, gap: float = gap) -> float:
                w = b_s * c - c * c
                return float(gamma * (b_s - 2 * c) * w ** (gamma - 1) - discount * gap * k * math.exp(-k * c))

            if gap <= 0 or foc(cmax * (1 - 1e-12)) >= 0:
                c = cmax
            else:
                c = float(brentq(foc, 1e-12 * cmax, cmax * (1 - 1e-12), xtol=tol))
            if abs(c - c_star) < tol:
                break
            c_star = 0.5 * (c_star + c)  # damped, so that C* = C is reached without oscillating
        p = adaptive_infection_probability(c, c, s, i, z, c_i, c_z, beta)
        v_s_next = adaptive_utility(c, b_s, gamma) + discount * ((1 - p) * v_s_next + p * v_i_next)
        c_now = c
    return c_now
