"""Mean-field results for interacting run-and-tumble particles whose speed falls
with density (PM-514; Tailleur and Cates, Phys. Rev. Lett. 100 (2008) 218103,
Eqs. 18-19, arXiv:0803.1069v2), for v(rho) = v0 exp[-lambda phi arctan(rho/phi)]
and left-right symmetry (psi = 0)."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq, fsolve

__all__ = [
    "binodals",
    "mips_chemical_potential",
    "mips_curvature",
    "mips_free_energy",
    "spinodals",
]


def mips_free_energy(rho: float, v0: float, lam: float, phi: float) -> float:
    """f(rho) = rho(ln rho - 1) + int_0^rho ln v(u) du (Eq. 18 with psi = 0)."""
    integral = rho * math.atan(rho / phi) - phi / 2 * math.log1p((rho / phi) ** 2)
    return rho * (math.log(rho) - 1) + rho * math.log(v0) - lam * phi * integral


def mips_chemical_potential(rho: float, v0: float, lam: float, phi: float) -> float:
    """f'(rho) = ln rho + ln v(rho)."""
    return math.log(rho) + math.log(v0) - lam * phi * math.atan(rho / phi)


def mips_curvature(rho: float, lam: float, phi: float) -> float:
    """Eq. 19: f''(rho) = 1/rho + d ln v/d rho = 1/rho - lambda / (1 + (rho/phi)^2)."""
    return 1.0 / rho - lam / (1.0 + (rho / phi) ** 2)


def spinodals(lam: float, phi: float) -> tuple[float, float] | None:
    """Densities where f'' = 0: roots of rho^2 - lambda phi^2 rho + phi^2 = 0, or None
    when the uniform state is stable at every density (phi <= 2/lambda)."""
    disc = (lam * phi ** 2) ** 2 - 4 * phi ** 2
    if disc <= 0:
        return None
    r = math.sqrt(disc)
    return ((lam * phi ** 2 - r) / 2, (lam * phi ** 2 + r) / 2)


def binodals(v0: float, lam: float, phi: float) -> tuple[float, float]:
    """The common-tangent densities (rho_gas, rho_dense) of f."""
    sp = spinodals(lam, phi)
    if sp is None:
        raise ValueError("no phase separation: phi must exceed 2/lambda")
    mu = lambda r: mips_chemical_potential(r, v0, lam, phi)  # noqa: E731
    f = lambda r: mips_free_energy(r, v0, lam, phi)  # noqa: E731

    def eqs(z: np.ndarray) -> list[float]:
        a, b = np.exp(z)
        return [mu(a) - mu(b), (f(b) - f(a)) / (b - a) - mu(a)]

    a, b = np.exp(fsolve(eqs, np.log([sp[0] / 3, sp[1] * 1.5]), xtol=1e-13))
    if not a < sp[0] < sp[1] < b:
        # fall back: bracket the equal-area condition on the chemical potential
        def gap(m: float) -> float:
            lo = brentq(lambda r: mu(r) - m, 1e-12, sp[0])
            hi = brentq(lambda r: mu(r) - m, sp[1], 1e12)
            return (f(hi) - f(lo)) / (hi - lo) - m
        m = brentq(gap, mu(sp[1]) + 1e-12, mu(sp[0]) - 1e-12)
        a = brentq(lambda r: mu(r) - m, 1e-12, sp[0])
        b = brentq(lambda r: mu(r) - m, sp[1], 1e12)
    return float(a), float(b)
