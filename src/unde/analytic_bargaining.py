"""Closed forms from M. Manea, 'Bargaining in stationary networks' (Amer.
Econ. Rev. 101 (2011) 2042-2080), for PM-404.

The networks of Example 1 are given in players 1..5 of the paper, here
0..4.  The text names links (1,3), (1,4), (1,5), (2,5) and says g2 is g1
without (2,4); with g1 = those five links every closed form of Example 1
is reproduced to rounding, and g2's are reproduced with g1's selection
probability 1/5 kept on its four links.
"""

from __future__ import annotations

import math

__all__ = ["EXAMPLE1_G1", "EXAMPLE1_G2", "example1_g1_payoffs", "example1_g2_payoffs",
           "example1_g2_threshold", "theorem3_bounds"]

#: Example 1, network g1 (Figure 2), players 1..5 as 0..4
EXAMPLE1_G1 = ((0, 2), (0, 3), (0, 4), (1, 4), (1, 3))
#: Example 1, network g2 = g1 without the link (2, 4)
EXAMPLE1_G2 = ((0, 2), (0, 3), (0, 4), (1, 4))


def example1_g1_payoffs(d: float) -> tuple[float, float, float, float, float]:
    """Equilibrium payoffs (v1..v5) of g1 at discount factor d (p_ij = 1/5)."""
    den = 5 * (100 - 220 * d + 158 * d ** 2 - 37 * d ** 3)
    v45 = (100 - 165 * d + 67 * d ** 2) / den
    return ((150 - 250 * d + 103 * d ** 2) / den, (100 - 160 * d + 63 * d ** 2) / den,
            2 * (25 - 40 * d + 16 * d ** 2) / den, v45, v45)


def example1_g2_threshold() -> float:
    """delta-bar = 10 (9 - sqrt 2) / 79 ~ 0.9602, above which g2's link (1, 5) disagrees."""
    return 10 * (9 - math.sqrt(2)) / 79


def example1_g2_payoffs(d: float) -> tuple[float, float, float, float, float]:
    """Equilibrium payoffs (v1..v5) of g2 at discount factor d (p_ij = 1/5)."""
    if d <= example1_g2_threshold():
        den = 5 * (200 - 460 * d + 346 * d ** 2 - 85 * d ** 3)
        v34 = 2 * (50 - 85 * d + 36 * d ** 2) / den
        return ((300 - 520 * d + 223 * d ** 2) / den, (100 - 160 * d + 63 * d ** 2) / den,
                v34, v34, 2 * (100 - 170 * d + 71 * d ** 2) / den)
    v25 = 1 / (2 * (5 - 4 * d))
    return (2 / (10 - 7 * d), v25, 1 / (10 - 7 * d), 1 / (10 - 7 * d), v25)


def theorem3_bounds(m: int, partners: int) -> tuple[float, float]:
    """Theorem 3: for a mutually estranged set M with partners L, min over M of the limit
    payoffs is at most |L|/(|M|+|L|) and max over L at least |M|/(|M|+|L|)."""
    return partners / (m + partners), m / (m + partners)
