"""Gradual information diffusion with momentum traders (H. Hong and J. C.
Stein, 'A unified theory of underreaction, momentum trading, and
overreaction in asset markets', J. Finance 54 (1999); results for PM-479).

Eq. (A2): Delta P_t = (1/z) sum_(i=0..z-1) e_(t+i) + phi Delta P_(t-1)
- phi Delta P_(t-j-1): each news shock enters the price over z periods,
and momentum traders of horizon j add phi times last period's change.
Eq. (7)/(A7)-(A8): phi = gamma cov(P_(t+j) - P_t, Delta P_(t-1)) /
(var(Delta P) var(P_(t+j) - P_t | Delta P_(t-1))).  Eq. (A9): the process
is covariance stationary when the roots of 1 - phi x + phi x^(j+1) lie
outside the unit circle.  Eq. (2): the rational price P*_t = D_(t+z-1).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "hs_autocovariance",
    "hs_equilibrium",
    "hs_impulse",
    "hs_phi_map",
    "hs_pricing_error_sd",
    "hs_stationary",
]

Floats = NDArray[np.float64]
HORIZON = 4000


def hs_impulse(phi: float, z: int, j: int, horizon: int = HORIZON) -> Floats:
    """Delta P_k after one unit shock that starts to spread at k = 0
    (Eq. A2): it enters at 1/z for z periods; the cumulative sum is the
    cumulative impulse response of Figs. 1-3 and Tables AI-AIV."""
    psi = np.zeros(horizon)
    for k in range(horizon):
        x = 1.0 / z if k < z else 0.0
        if k >= 1:
            x += phi * psi[k - 1]
        if k >= j + 1:
            x -= phi * psi[k - j - 1]
        psi[k] = x
    return psi


def hs_autocovariance(phi: float, z: int, j: int, sigma: float, lags: int) -> Floats:
    """a_k = E[Delta P_t Delta P_(t-k)] for k = 0..lags, sigma^2 sum_m
    psi_m psi_(m+k)."""
    psi = hs_impulse(phi, z, j)
    out: Floats = sigma**2 * np.array([float(psi[: len(psi) - k] @ psi[k:]) for k in range(lags + 1)])
    return out


def hs_phi_map(phi: float, z: int, j: int, sigma: float, gamma: float) -> float:
    """The right side of Eq. (7) when the price follows Eq. (A2) with phi:
    cov = a_2 + ... + a_(j+1), var(P_(t+j) - P_t) = j a_0 + 2 sum_(k<j)
    (j - k) a_k, conditional variance var - cov^2 / a_0."""
    a = hs_autocovariance(phi, z, j, sigma, j + 1)
    cov = float(a[2 : j + 2].sum())
    var = j * a[0] + 2.0 * float(sum((j - k) * a[k] for k in range(1, j)))
    cond = var - cov**2 / a[0]
    return float(gamma * cov / (a[0] * cond))


def hs_stationary(phi: float, j: int) -> bool:
    """Eq. (A9): every root of 1 - phi x + phi x^(j+1) outside the unit circle."""
    if phi == 0:
        return True
    coeffs = np.zeros(j + 2)
    coeffs[0] = phi  # x^(j+1)
    coeffs[j] = -phi  # x
    coeffs[j + 1] = 1.0
    return bool(np.all(np.abs(np.roots(coeffs)) > 1.0))


def hs_equilibrium(z: int, j: int, sigma: float, gamma: float, grid: int = 400) -> float:
    """The smallest covariance-stationary fixed point phi of Eq. (7): scan
    phi upward from 0 (where the map exceeds phi, Lemma 1) to the first
    crossing and refine it by bisection.  NaN if none is found."""
    prev = 1e-9
    gprev = hs_phi_map(prev, z, j, sigma, gamma) - prev
    for phi in np.linspace(1e-3, 0.999, grid):
        if not hs_stationary(float(phi), j):
            return float("nan")
        g = hs_phi_map(float(phi), z, j, sigma, gamma) - float(phi)
        if g <= 0 < gprev:
            lo, hi = prev, float(phi)
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if hs_phi_map(mid, z, j, sigma, gamma) - mid > 0:
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)
        prev, gprev = float(phi), g
    return float("nan")


def hs_pricing_error_sd(phi: float, z: int, j: int, sigma: float) -> float:
    """Standard deviation of P_t - P*_t: each shock's cumulative response
    minus the 1 that P* (Eq. 2) assigns it from the start."""
    cum = np.cumsum(hs_impulse(phi, z, j))
    return float(sigma * np.sqrt(((cum - 1.0) ** 2).sum()))
