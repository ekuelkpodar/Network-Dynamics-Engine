"""Closed forms for the Kardar-Parisi-Zhang interface (PM-245; equation numbers
of Kardar, Parisi, Zhang 1986) and for the adaptive tube network of Physarum
(PM-249; equation and section numbers of Tero, Kobayashi, Nakagaki 2007).
:mod:`unde.analytic` re-exports the functions.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

__all__ = ["edwards_wilkinson_width_squared", "kpz_coupling", "kpz_deterministic_height",
           "kpz_exponents", "kpz_stationary_width_squared", "physarum_coexistence_threshold",
           "physarum_flux_response", "physarum_two_tube_equilibrium", "physarum_two_tube_winner"]


# ---------------------------------------------------------------- PM-245
def kpz_exponents(nonlinear: bool = True) -> tuple[float, float, float]:
    """Exponents of an interface above a line (d = 1): (chi, z, chi / z).

    The width of a system of size L grows as t^(chi/z) and saturates at L^chi
    after a time of order L^z.  With the nonlinear term: chi = 1/2 and
    z = 3/2, exact (the source's case (a)).  Without it (lambda = 0, the
    "ideal" interface): chi = (2 - d)/2 = 1/2 and z = 2.
    """
    return (0.5, 1.5, 1.0 / 3.0) if nonlinear else (0.5, 2.0, 0.25)


def kpz_coupling(nu: float, lam: float, noise: float) -> float:
    """The source's effective coupling constant squared, lambda^2 D / nu^3
    (below Eq. 5a).  In one dimension it is an inverse length: the distance
    beyond which the nonlinear term matters is of the order of its inverse."""
    if not nu > 0:
        raise ValueError("nu must be positive")
    return lam * lam * noise / nu ** 3


def _ring_modes(sites: int, dx: float) -> np.ndarray:
    """Eigenvalues of minus the second difference on a ring, without the zero mode."""
    q = 2.0 * math.pi * np.arange(1, sites) / sites
    return np.asarray((2.0 - 2.0 * np.cos(q)) / (dx * dx))


def kpz_stationary_width_squared(sites: int, dx: float, nu: float, noise: float) -> float:
    """Mean squared width of the stationary interface on a ring of ``sites``
    sites: (D dx / nu) (n^2 - 1) / (12 n), which tends to D L / (12 nu) for a
    long ring of length L = n dx.

    This is the value of the linear equation; in one dimension the nonlinear
    term does not change the stationary distribution (the source's
    fluctuation-dissipation theorem), and the form of that term on the sites
    used by the engine keeps this exactly.
    """
    if sites < 2 or not (dx > 0 and nu > 0 and noise >= 0):
        raise ValueError("needs at least two sites, positive dx and nu, and a noise that is not negative")
    return noise * dx / nu * (sites * sites - 1.0) / (12.0 * sites)


def edwards_wilkinson_width_squared(sites: int, dx: float, nu: float, noise: float, t: float,
                                    dt: float | None = None) -> float:
    """Mean squared width at time t of the linear equation (lambda = 0) on a
    ring, started flat.

    Every Fourier mode q of the heights is an independent Ornstein-Uhlenbeck
    process with decay rate nu k_q, k_q = (2 - 2 cos q) / dx^2, and noise
    variance 2 D / dx per unit time, so

        <w^2>(t) = (1/n) sum over q != 0 of  (D / (dx nu k_q)) (1 - exp(-2 nu k_q t)).

    With ``dt`` the result is exact for the stochastic Heun scheme with that
    step instead: a mode is multiplied by g = 1 - z + z^2/2 (z = nu k_q dt)
    per step and receives noise of variance (1 - z/2)^2 2 D dt / dx, so its
    variance after m = t / dt steps is that amount times (1 - g^(2m)) / (1 - g^2).
    """
    if sites < 2 or not (dx > 0 and nu > 0 and noise >= 0 and t >= 0):
        raise ValueError("needs at least two sites, positive dx and nu, and noise and time that are not negative")
    k = _ring_modes(sites, dx)
    if dt is None:
        var = noise / (dx * nu * k) * -np.expm1(-2.0 * nu * k * t)
    else:
        steps = round(t / dt)
        z = nu * k * dt
        gain = 1.0 - z + 0.5 * z * z
        var = (1.0 - 0.5 * z) ** 2 * 2.0 * noise * dt / dx * (1.0 - gain ** (2 * steps)) / (1.0 - gain * gain)
    return float(var.sum() / sites)


def kpz_deterministic_height(x: float, t: float, nu: float, lam: float,
                             initial: Callable[[float], float]) -> float:
    """Height at place x and time t of the equation without noise, from the
    initial profile ``initial`` (the source's Eq. 4 in one dimension):

        h(x, t) = (2 nu / lambda) ln  integral d xi (4 pi nu t)^(-1/2)
                                      exp[-(x - xi)^2 / (4 nu t) + (lambda / 2 nu) h0(xi)].

    The integral is done numerically over 12 widths of the Gaussian on either
    side of x; the initial profile must be bounded.
    """
    if not (nu > 0 and t > 0 and lam != 0):
        raise ValueError("nu and t must be positive and lambda must not be 0")
    spread = math.sqrt(4.0 * nu * t)

    def weight(xi: float) -> float:
        return math.exp(-((x - xi) / spread) ** 2 + lam / (2.0 * nu) * initial(xi)) / (spread * math.sqrt(math.pi))

    total, _ = quad(weight, x - 12.0 * spread, x + 12.0 * spread, limit=500, epsabs=1e-13, epsrel=1e-13)
    return 2.0 * nu / lam * math.log(total)


# ---------------------------------------------------------------- PM-249
def physarum_flux_response(q: float, response: str = "power", mu: float = 1.0, a: float = 0.0) -> float:
    """f(Q) of the adaptation equation dD/dt = f(|Q|) - D in the source's
    dimensionless form (Section 3.3): ``power`` (Type I) Q^mu, ``saturating``
    (Type II) (1 + a) Q^mu / (1 + a Q^mu).  f(0) = 0 and f(1) = 1."""
    if q < 0 or not mu > 0:
        raise ValueError("the flux must not be negative and mu must be positive")
    if response == "power":
        return float(q ** mu)
    if response == "saturating":
        return float((1.0 + a) * q ** mu / (1.0 + a * q ** mu))
    raise ValueError("response must be 'power' or 'saturating'")


def physarum_two_tube_equilibrium(mu: float, length_1: float, length_2: float) -> tuple[float, float]:
    """Conductivities (D1, D2) of the equilibrium B in which two tubes between
    the same two nodes both carry flux, for f(Q) = Q^mu with mu != 1
    (Section 5.2):

        D1 = [1 / (1 + (L1/L2)^(1/(1-mu)))]^mu,   D2 = [1 / (1 + (L2/L1)^(1/(1-mu)))]^mu.

    Stable for mu < 1 (the final state from any start), a saddle for mu > 1.
    """
    if not (mu > 0 and mu != 1 and length_1 > 0 and length_2 > 0):
        raise ValueError("mu must be positive and not 1, and the lengths positive")
    e = 1.0 / (1.0 - mu)
    return ((1.0 / (1.0 + (length_1 / length_2) ** e)) ** mu,
            (1.0 / (1.0 + (length_2 / length_1) ** e)) ** mu)


def physarum_two_tube_winner(mu: float, length_1: float, length_2: float,
                             start_1: float, start_2: float) -> int:
    """Which of two tubes between the same two nodes remains for f(Q) = Q^mu
    (the table of Section 5.2): 1 or 2, or 0 when both remain.

    mu < 1: both.  mu = 1: the shorter one, whatever the start (both when the
    lengths are equal).  mu > 1: the one with the greater D^(mu-1) / L^mu at
    the start (0 on the separatrix itself).
    """
    if not (mu > 0 and length_1 > 0 and length_2 > 0 and start_1 > 0 and start_2 > 0):
        raise ValueError("mu, the lengths and the initial conductivities must be positive")
    if mu < 1:
        return 0
    if mu == 1:
        return 0 if length_1 == length_2 else (1 if length_1 < length_2 else 2)
    one = start_1 ** (mu - 1.0) / length_1 ** mu
    two = start_2 ** (mu - 1.0) / length_2 ** mu
    return 0 if one == two else (1 if one > two else 2)


def _coexistence_points(a: float, mu: float, length_1: float, length_2: float) -> int:
    """Number of equilibria of two tubes with both conductivities positive,
    for the saturating response.

    At such an equilibrium D_i = f(Q_i) and Q_1 / Q_2 = (D_1 / L_1) / (D_2 / L_2),
    so the share q = Q_1 solves L_2 g(q) = L_1 g(1 - q) with
    g(q) = f(q) / q = (1 + a) q^(mu-1) / (1 + a q^mu).  Counted as sign
    changes on a fine grid of q.
    """
    q = np.linspace(0.0, 1.0, 20_001)[1:-1]

    def g(x: np.ndarray) -> np.ndarray:
        return np.asarray(x ** (mu - 1.0) / (1.0 + a * x ** mu))

    gap = length_2 * g(q) - length_1 * g(1.0 - q)
    return int(np.count_nonzero(np.sign(gap[1:]) != np.sign(gap[:-1])))


def physarum_coexistence_threshold(mu: float, length_1: float, length_2: float) -> float:
    """Critical value a_c of the saturating response for two tubes of
    different lengths between the same two nodes (Section 5.3).

    Below a_c the only equilibrium with both tubes is the unstable point B and
    one tube vanishes; above a_c two more equilibria exist, one of them stable
    (C1), so both tubes can remain.  Found by bisection on the number of
    equilibria (one below, three above).  Needs mu > 1 and different lengths.
    Own calculation from the equilibrium condition; the source reports only
    the number a_c = 24.73 for mu = 3, L1 = 1, L2 = 1.1.
    """
    if not (mu > 1 and length_1 > 0 and length_2 > 0 and length_1 != length_2):
        raise ValueError("needs mu > 1 and two different positive lengths")
    high = 1.0
    while _coexistence_points(high, mu, length_1, length_2) < 3:
        high *= 2.0
        if high > 1e9:
            return math.inf
    low = high / 2.0 if high > 1.0 else 0.0
    return float(brentq(lambda a: _coexistence_points(a, mu, length_1, length_2) - 2.0, low, high,
                        xtol=1e-9))
