"""Results for colour-avoiding percolation on Erdos-Renyi graphs (PM-548).

S. M. Krause, M. M. Danziger and V. Zlatic, 'Optimal redundancy against
disjoint vulnerabilities in networks', arXiv:1503.04058v1 (2015), the
preprint of 'Hidden connectivity in networks with vulnerable classes of
nodes', Phys. Rev. X 6 (2016) 041022.  Colours are uniform, r_c = 1/C,
and for an Erdos-Renyi graph g0(z) = g1(z) = exp(k (z - 1)).
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext

__all__ = [
    "color_avoiding_infinite",
    "color_avoiding_size",
    "color_avoiding_threshold",
    "color_avoiding_two",
    "er_giant_component",
]


def _root(f: object, start: float = 0.0, n: int = 100_000) -> float:
    x = start
    for _ in range(n):
        y = f(x)  # type: ignore[operator]
        if abs(y - x) < 1e-15:
            return float(y)
        x = y
    return float(x)


def _u(k: float) -> float:
    """Chance that a link does not lead to the giant component: u = g1(u)."""
    return _root(lambda z: math.exp(k * (z - 1.0)))


def _u_bar(k: float, colors: int) -> float:
    """u_cbar = r + (1 - r) g1(u_cbar), site percolation keeping 1 - 1/C of the nodes."""
    r = 1.0 / colors
    return _root(lambda z: r + (1.0 - r) * math.exp(k * (z - 1.0)))


def er_giant_component(k: float) -> float:
    """S = 1 - g0(u), the giant component of ordinary percolation."""
    return 1.0 - math.exp(k * (_u(k) - 1.0))


def color_avoiding_size(k: float, colors: int) -> float:
    """Eq. 4: S_color,C for an Erdos-Renyi graph of mean degree k with C uniform colours."""
    if colors < 2:
        raise ValueError("colour avoidance needs at least two colours")
    u = _u(k)
    if 1.0 - u < 1e-12:
        return 0.0
    big_u = 1.0 - (1.0 - _u_bar(k, colors)) / ((1.0 - u) * (1.0 - 1.0 / colors))
    # the alternating sum cancels badly for many colours: add it up in 80 digits
    with localcontext() as ctx:
        ctx.prec = 80
        du, dbig, dk, dc = Decimal(u), Decimal(big_u), Decimal(k), Decimal(colors)
        total = Decimal(0)
        for j in range(colors + 1):
            inner = (Decimal(j) / dc) * dbig ** (j - 1) if j else Decimal(0)
            inner += (dc - j) / dc * dbig ** j
            term = (dk * (du + (1 - du) * inner - 1)).exp()
            total += (-1) ** j * math.comb(colors, j) * term
        return max(float(total), 0.0)


def color_avoiding_two(k: float) -> float:
    """Eq. 5: S_color,2 = 1 - 2 g0(u_1bar) + g0(2 u_1bar - 1)."""
    ub = _u_bar(k, 2)
    return 1.0 - 2.0 * math.exp(k * (ub - 1.0)) + math.exp(k * (2.0 * ub - 2.0))


def color_avoiding_infinite(k: float) -> float:
    """Eq. 6: S_color,inf = S - (1 - u) g0'(u), the giant 2-core."""
    u = _u(k)
    return er_giant_component(k) - (1.0 - u) * k * math.exp(k * (u - 1.0))


def color_avoiding_threshold(colors: int) -> float:
    """Eq. 8: k_crit = C / (C - 1) for an Erdos-Renyi graph; S_color ~ (k - k_crit)^C."""
    if colors < 2:
        raise ValueError("colour avoidance needs at least two colours")
    return colors / (colors - 1.0)
