"""Stationary states of the Shigesada-Kawasaki-Teramoto model (N. Shigesada,
K. Kawasaki and E. Teramoto, 'Spatial segregation of interacting
species', J. Theor. Biol. 79 (1979); results for PM-574).

Totals are taken over cells of width dx (midpoint rule), the way the
engine counts them, so profiles here and in the engine agree to O(dx^2).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

__all__ = [
    "shigesada_alpha_over_beta",
    "shigesada_lyapunov",
    "shigesada_pair_eq24",
    "shigesada_single_stationary",
]

Arr = NDArray[np.float64]


def _level(u: Arr, alpha: float, beta: float, k: float) -> Arr:
    """Solve 2 beta n + alpha ln n = k - U for n at every point."""
    if beta == 0:
        return np.exp((k - u) / alpha)
    out = np.empty_like(u)
    for i, ui in enumerate(u):
        rhs = k - ui

        def g(n: float, rhs: float = rhs) -> float:
            return 2 * beta * n + alpha * math.log(n) - rhs

        hi = max(1.0, rhs / (2 * beta)) + 1.0
        out[i] = brentq(g, 1e-300, hi, xtol=1e-15, rtol=1e-14)
    return out


def shigesada_single_stationary(u: Arr, dx: float, total: float, alpha: float, beta: float,
                                gamma: float = 1.0) -> Arr:
    """Eq. 13, 2 beta (n* - n(0)) + alpha ln(n*/n(0)) = -(U - U(0)), for one species with
    the given total; gamma scales the potential as in Eq. 17."""
    ug = gamma * np.asarray(u, dtype=np.float64)

    def mass(k: float) -> float:
        return float(_level(ug, alpha, beta, k).sum() * dx - total)

    lo, hi = float(ug.min()) - 50 * alpha, float(ug.max()) + 2 * beta * total / dx + 50 * alpha
    return _level(ug, alpha, beta, brentq(mass, lo, hi, xtol=1e-14))


def shigesada_lyapunov(n: Arr, n_star: Arr, dx: float, alpha: float, beta: float) -> float:
    """Eq. 14: H = int {alpha n ln(n/n*) - alpha (n - n*) + beta (n - n*)^2} dx >= 0."""
    return float(np.sum(alpha * n * np.log(n / n_star) - alpha * (n - n_star) + beta * (n - n_star) ** 2) * dx)


def shigesada_alpha_over_beta(n: Arr, n_prime: Arr, i0: int = 0) -> Arr:
    """Eq. 16: 2 {n'(x) - n(x) + n(0) - n'(0)} / ln {n(x) n'(0) / (n'(x) n(0))} = alpha / beta, at every
    point x other than the reference point ``i0``."""
    num = 2 * (n_prime - n + n[i0] - n_prime[i0])
    den = np.log(n * n_prime[i0] / (n_prime * n[i0]))
    return np.asarray(np.delete(num / den, i0), dtype=np.float64)


def shigesada_pair_eq24(u: Arr, dx: float, n1: float, n2: float, *, alpha1: float, alpha2: float,
                        beta21: float, gamma1: float = 1.0, gamma2: float = 1.0) -> tuple[Arr, Arr]:
    """Eq. 24 for beta11 = beta12 = beta22 = 0: n1* = C1 exp(-gamma1 U / alpha1) and
    n2* = C2 (alpha2 + beta21 n1*)^(-1 - e) n1*^e with e = alpha1 gamma2 / (alpha2 gamma1)."""
    w = np.exp(-gamma1 * (np.asarray(u, dtype=np.float64) - float(np.min(u))) / alpha1)
    s1 = w * n1 / (w.sum() * dx)
    e = alpha1 * gamma2 / (alpha2 * gamma1)
    w2 = (alpha2 + beta21 * s1) ** (-1 - e) * (s1 / s1.max()) ** e
    return s1, w2 * n2 / (w2.sum() * dx)
