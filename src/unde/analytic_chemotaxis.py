"""Linear stability of the Keller-Segel slime-mould model (E. F. Keller and
L. A. Segel, 'Initiation of slime mold aggregation viewed as an
instability', J. Theor. Biol. 26 (1970); results for PM-331).

The simplified model (Eqs. 3.4-3.5) for the acrasin concentration rho and
the amoeba density a is

    d rho/dt = -k(rho) rho + a f(rho) + D_rho lap rho,
    d a/dt   = -div(D1 grad rho) + div(D2 grad a),

with enzyme decay k(rho) = k_max / (1 + K rho) (Eq. 3.4b, k_max = eta0 k2 K)
and the chemotactic coefficient D1 = delta a / rho (Eq. 2.3).  This library
takes the production per amoeba f(rho) = f0 + f1 rho (the source leaves f
general).  The uniform state obeys a0 f(rho0) = k(rho0) rho0 (Eq. 4.2).
"""

from __future__ import annotations

import math

from scipy.optimize import brentq

__all__ = [
    "keller_segel_decay",
    "keller_segel_drop_critical",
    "keller_segel_equilibrium",
    "keller_segel_growth_rate",
    "keller_segel_kbar",
    "keller_segel_unstable",
]


def keller_segel_decay(rho: float, k_max: float, k_sat: float) -> float:
    """Eq. 3.4b: k(rho) = k_max / (1 + K rho)."""
    return k_max / (1.0 + k_sat * rho)


def keller_segel_equilibrium(a0: float, k_max: float, k_sat: float, f0: float, f1: float) -> float:
    """Eq. 4.2: the acrasin level rho0 with a0 (f0 + f1 rho0) = k(rho0) rho0."""
    def g(r: float) -> float:
        return a0 * (f0 + f1 * r) - keller_segel_decay(r, k_max, k_sat) * r

    hi = 1.0
    while g(hi) > 0:
        hi *= 2.0
        if hi > 1e12:
            raise ValueError("no uniform state: production outpaces decay at every acrasin level")
    return float(brentq(g, 0.0, hi, xtol=1e-14, rtol=1e-14))


def keller_segel_kbar(rho0: float, k_max: float, k_sat: float) -> float:
    """Eq. 4.7: k_bar = k(rho0) + rho0 k'(rho0)."""
    return k_max / (1.0 + k_sat * rho0) ** 2


def keller_segel_growth_rate(q: float, *, a0: float, rho0: float, delta: float, d2: float, d_rho: float,
                             k_max: float, k_sat: float, f0: float, f1: float) -> float:
    """The larger root sigma of the dispersion relation, Eq. 4.11:
    sigma^2 - sigma (F - q^2 D2) - (q^2 f D1 + q^2 D2 F) = 0 with
    F = f'(rho0) a0 - k_bar - q^2 D_rho (Eq. 4.10) and D1 = delta a0 / rho0."""
    q2 = q * q
    f = f0 + f1 * rho0
    big_f = f1 * a0 - keller_segel_kbar(rho0, k_max, k_sat) - q2 * d_rho
    d1 = delta * a0 / rho0
    b = -(big_f - q2 * d2)
    c = -(q2 * f * d1 + q2 * d2 * big_f)
    return (-b + math.sqrt(b * b - 4 * c)) / 2.0


def keller_segel_unstable(q: float, *, a0: float, rho0: float, delta: float, d2: float, d_rho: float,
                          k_max: float, k_sat: float, f0: float, f1: float) -> bool:
    """Eq. 4.13 broken: D1 f(rho0) + D2 f'(rho0) a0 > D2 (k_bar + D_rho q^2)."""
    d1 = delta * a0 / rho0
    kbar = keller_segel_kbar(rho0, k_max, k_sat)
    return d1 * (f0 + f1 * rho0) + d2 * f1 * a0 > d2 * (kbar + d_rho * q * q)


def keller_segel_drop_critical(area: float, *, d2: float, d_rho: float, kbar: float) -> float:
    """Appendix B, Eq. B.4: in a circular drop of area A the instability starts when
    B = D1 f + D2 f' a0 exceeds B_c = Phi (1 + Psi / A), Phi = D2 k_bar, Psi = 45 D_rho / k_bar."""
    return d2 * kbar * (1.0 + 45.0 * d_rho / kbar / area)
