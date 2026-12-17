"""Results for social balance dynamics on complete graphs (PM-352, Antal,
Krapivsky, Redner 2005).  Re-exported by :mod:`unde.analytic`."""

from __future__ import annotations

import math

from scipy.integrate import solve_ivp

__all__ = ["balance_density_ctd", "balance_density_ltd", "balance_stationary_density",
           "balance_triad_densities"]


def balance_stationary_density(p: float) -> float:
    """rho_inf, the stationary density of friendly links of local triad
    dynamics on an infinite complete graph: 1 / (sqrt(3 (1 - 2p)) + 1) for
    p <= 1/2 and 1 for p >= 1/2 (Eq. 8).  Exact in that limit."""
    if p >= 0.5:
        return 1.0
    return 1.0 / (math.sqrt(3.0 * (1.0 - 2.0 * p)) + 1.0)


def balance_triad_densities(rho: float) -> tuple[float, float, float, float]:
    """n_k = C(3, k) rho^(3-k) (1 - rho)^k, the triad densities of an
    uncorrelated state (Eq. 7)."""
    return tuple(math.comb(3, k) * rho ** (3 - k) * (1 - rho) ** k for k in range(4))  # type: ignore[return-value]


def balance_density_ltd(t: float, p: float, rho0: float) -> float:
    """rho(t) under local triad dynamics from an uncorrelated start: the
    solution of d rho/dt = 3 (2p - 1) rho^2 (1 - rho) + (1 - rho)^3 (Eq. 9,
    whose integral form is Eq. 10).  At p = 1/2 it is Eq. (11):
    1 - (1 - rho0) / sqrt(1 + 2 (1 - rho0)^2 t).  Mean-field, exact for an
    infinite complete graph."""
    if t <= 0:
        return rho0
    if p == 0.5:
        return 1.0 - (1.0 - rho0) / math.sqrt(1.0 + 2.0 * (1.0 - rho0) ** 2 * t)
    sol = solve_ivp(lambda _s, y: [3.0 * (2.0 * p - 1.0) * y[0] ** 2 * (1.0 - y[0]) + (1.0 - y[0]) ** 3],
                    (0.0, float(t)), [rho0], rtol=1e-10, atol=1e-12)
    return float(sol.y[0, -1])


def balance_density_ctd(t: float, rho0: float) -> float:
    """rho(t) = 1 - (1 - rho0) e^(-t) under constrained triad dynamics on a
    large uncorrelated complete graph, where only hostile links flip (Eq.
    24).  The source finds it holds for rho0 above about 1/2; below, the
    network ends bipolar instead."""
    return 1.0 - (1.0 - rho0) * math.exp(-t)
