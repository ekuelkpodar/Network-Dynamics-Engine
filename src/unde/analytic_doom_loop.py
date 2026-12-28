"""Closed forms from V. Acharya, I. Drechsler and P. Schnabl, 'A pyrrhic
victory? Bank bailouts and sovereign credit risk' (J. Finance 69 (2014)
2689-2739), for PM-517."""

from __future__ import annotations

__all__ = ["bond_price_uniform", "default_probability_uniform", "laffer_peak", "tax_revenue"]


def laffer_peak(gamma: float) -> float:
    """Lemma 3: with V(K1) = K1^gamma tax revenue peaks at theta_max = 1 - gamma."""
    return 1 - gamma


def tax_revenue(theta: float, gamma: float) -> float:
    """T = theta V(K1) with K1 from (1 - theta) gamma K1^(gamma - 1) = 1 (Eq. 7)."""
    return theta * ((1 - theta) * gamma) ** (gamma / (1 - gamma))


def bond_price_uniform(h: float, a: float, b: float) -> float:
    """Eq. (9), P0 = E[min(1, R/H)] for R uniform on [a, b]."""
    if h <= a:
        return 1.0
    if h >= b:
        return (a + b) / (2 * h)
    return ((h - a) * (h + a) / (2 * h) + (b - h)) / (b - a)


def default_probability_uniform(h: float, a: float, b: float) -> float:
    """Eq. (10), p_def = P(R < H) for R uniform on [a, b]."""
    return min(max((h - a) / (b - a), 0.0), 1.0)
