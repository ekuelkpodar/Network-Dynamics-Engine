"""Results for the colliding-cascades model (PM-568).

A. Gabrielov, V. Keilis-Borok, I. Zaliapin and W. I. Newman, 'Critical
transitions in colliding cascades', Phys. Rev. E 62 (2000) 237-249: the
steady loads of whole and broken elements (Eqs. 2.2-2.3, 2.5-2.6), the
weakened failure threshold (Eq. 2.7), the dimensionless parameters of
Sec. II F, the rupture areas of Sec. V A 2 and the ultrametric distance of
Sec. V C 1.  Loads are in units of the threshold theta and times in units
of theta / v, where v is the loading rate.
"""

from __future__ import annotations

__all__ = [
    "broken_steady_load",
    "dimensionless_alpha",
    "dimensionless_gamma",
    "failure_threshold",
    "level_sizes",
    "rupture_area",
    "time_unit",
    "ultrametric_distance",
    "whole_steady_load",
]


def whole_steady_load(gamma: float) -> float:
    """theta v / (v + beta) in units of theta: 1 / (1 + gamma) (Eqs. 2.2, 2.5)."""
    return 1.0 / (1.0 + gamma)


def broken_steady_load(alpha: float) -> float:
    """v / alpha in units of theta: 1 / alpha~ (Eqs. 2.3, 2.6)."""
    return 1.0 / alpha


def failure_threshold(q: float, s: float, broken_children: int, broken_siblings: int) -> float:
    """theta q^-(broken children) s^-(broken siblings), theta = 1 (Eq. 2.7)."""
    return float(q ** (-broken_children) * s ** (-broken_siblings))


def dimensionless_gamma(beta: float, loading_rate: float) -> float:
    """gamma = beta / v (Sec. II F)."""
    return beta / loading_rate


def dimensionless_alpha(alpha: float, theta: float, loading_rate: float) -> float:
    """alpha~ = alpha theta / v (Sec. II F)."""
    return alpha * theta / loading_rate


def time_unit(theta: float, loading_rate: float) -> float:
    """t0 = theta / v (Sec. II F): a faster loading rate shortens every time in the model."""
    return theta / loading_rate


def level_sizes(depth: int) -> list[int]:
    """Elements on levels 1 (bottom) to depth of the ternary tree: 3^(depth - m)."""
    return [3 ** (depth - m) for m in range(1, depth + 1)]


def rupture_area(magnitude: int, depth: int) -> float:
    """S = 3^(m - m_top), the share of the bottom level below an element (Sec. V A 2)."""
    return float(3.0 ** (magnitude - depth))


def ultrametric_distance(m1: int, g1: int, m2: int, g2: int) -> float:
    """r(i, j) = min(m_p - m1, m_p - m2) / m_p, with m_p the level of the lowest element
    from which both descend (Sec. V C 1); positions g count from 0 within a level."""
    a, b, la, lb = g1, g2, m1, m2
    while la < lb:
        a, la = a // 3, la + 1
    while lb < la:
        b, lb = b // 3, lb + 1
    mp = la
    while a != b:
        a, b, mp = a // 3, b // 3, mp + 1
    return min(mp - m1, mp - m2) / mp
