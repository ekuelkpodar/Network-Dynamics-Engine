"""Geomorphologic instantaneous unit hydrograph of a third-order basin
(I. Rodriguez-Iturbe and J. B. Valdes, 'The geomorphologic structure of
hydrologic response', Water Resources Research 15 (1979); results for
PM-380).

A drop of rain is a continuous-time Markov chain over stream orders: it
starts in order i with probability theta_i(0) (Eqs. 24-26), moves from
order 1 to order 2 or 3 with p_12, p_13 (Eqs. 22-23), waits an exponential
time of mean 1/lambda_i in order i, lambda_i = v / L_i with L_2 = L_1 R_L,
L_3 = L_1 R_L^2 (Eqs. 32-33).  The third-order stream is two stages 3a, 3b
of rate 2 lambda_3 (Eqs. 28-30).  The IUH is the density of the time to
reach the outlet (Eq. 31); Eqs. (44)-(45) give the regression forms of
its peak q_p = theta v and time to peak t_p = k / v.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

__all__ = [
    "giuh_generator",
    "giuh_initial",
    "giuh_iuh",
    "giuh_peak",
    "giuh_peak_regression",
    "giuh_phi14",
    "giuh_rates",
    "giuh_transitions",
]

Floats = NDArray[np.float64]
SECONDS_PER_HOUR = 3600.0


def giuh_initial(rb: float, ra: float) -> Floats:
    """theta_1(0), theta_2(0), theta_3(0) from Eqs. (24)-(26)."""
    t1 = rb**2 / ra**2
    t2 = rb / ra - (rb**3 + 2 * rb**2 - 2 * rb) / (ra**2 * (2 * rb - 1))
    t3 = 1 - rb / ra - rb * (rb**2 - 3 * rb + 2) / (ra**2 * (2 * rb - 1))
    return np.array([t1, t2, t3])


def giuh_transitions(rb: float) -> tuple[float, float]:
    """p_12 and p_13 from Eqs. (22)-(23)."""
    d = 2 * rb**2 - rb
    return (rb**2 + 2 * rb - 2) / d, (rb**2 - 3 * rb + 2) / d


def giuh_rates(rl: float, l_omega_km: float, v: float) -> Floats:
    """lambda_1, lambda_2, lambda_3 per hour from Eqs. (32)-(33), with the
    third-order length L_3 = L_Omega in km and v in m/s."""
    l3 = 1000.0 * l_omega_km
    lengths = np.array([l3 / rl**2, l3 / rl, l3])
    out: Floats = SECONDS_PER_HOUR * v / lengths
    return out


def giuh_generator(rb: float, rl: float, l_omega_km: float, v: float) -> Floats:
    """The transition rate matrix A of Eq. (30): states 1, 2, 3a, 3b, outlet."""
    l1, l2, l3 = giuh_rates(rl, l_omega_km, v)
    p12, p13 = giuh_transitions(rb)
    a = np.zeros((5, 5))
    a[0, :3] = [-l1, l1 * p12, l1 * p13]
    a[1, 1:3] = [-l2, l2]
    a[2, 2:4] = [-2 * l3, 2 * l3]
    a[3, 3:5] = [-2 * l3, 2 * l3]
    return a


def giuh_iuh(t: Floats, rb: float, ra: float, rl: float, l_omega_km: float, v: float) -> Floats:
    """IUH(t) = d theta_5 / dt (Eq. 31), per hour, at times t in hours:
    theta(t) = theta(0) exp(A t), and the outflow is 2 lambda_3 theta_3b."""
    a = giuh_generator(rb, rl, l_omega_km, v)
    th0 = np.concatenate([giuh_initial(rb, ra), [0.0, 0.0]])
    out = np.array([float((th0 @ expm(a * float(s)))[3]) for s in t])
    res: Floats = a[3, 4] * out
    return res


def giuh_peak(rb: float, ra: float, rl: float, l_omega_km: float, v: float) -> tuple[float, float]:
    """(q_p per hour, t_p in hours) of the IUH, found on a fine grid and
    refined by a golden-section search."""
    scale = 1000.0 * l_omega_km / (SECONDS_PER_HOUR * v)  # hours to cross the third-order stream
    grid = np.linspace(1e-4, 3.0, 600) * scale
    q = giuh_iuh(grid, rb, ra, rl, l_omega_km, v)
    i = int(np.argmax(q))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    g = (np.sqrt(5) - 1) / 2
    for _ in range(60):
        m1, m2 = hi - g * (hi - lo), lo + g * (hi - lo)
        f1, f2 = giuh_iuh(np.array([m1, m2]), rb, ra, rl, l_omega_km, v)
        if f1 < f2:
            lo = m1
        else:
            hi = m2
    tp = 0.5 * (lo + hi)
    return float(giuh_iuh(np.array([tp]), rb, ra, rl, l_omega_km, v)[0]), float(tp)


def giuh_peak_regression(rb: float, ra: float, rl: float, l_omega_km: float, v: float) -> tuple[float, float]:
    """Eqs. (44)-(45): q_p = 1.31 R_L^0.43 v / L_Omega and t_p = 0.44
    L_Omega (R_B / R_A)^0.55 R_L^-0.38 / v (L_Omega in km, v in m/s)."""
    return (1.31 * rl**0.43 / l_omega_km * v,
            0.44 * l_omega_km * (rb / ra) ** 0.55 * rl**-0.38 / v)


def giuh_phi14(t: Floats, lam: Floats, p13: float) -> Floats:
    """Eq. (13): the chance that a drop starting in order 1 has reached the
    outlet by time t, for the four-state model (exponential waiting time in
    order 3)."""
    l1, l2, l3 = lam
    p12 = 1.0 - p13
    out: Floats = (1 + l3 * (l2 - l1 * p13) / ((l2 - l1) * (l1 - l3)) * np.exp(-l1 * t)
                   + l1 * l3 * p12 / ((l2 - l1) * (l3 - l2)) * np.exp(-l2 * t)
                   + (l1 * l2 - l1 * l3 * p13) / ((l3 - l1) * (l2 - l3)) * np.exp(-l3 * t))
    return out
