"""Closed-form results for the network coordination game (PM-056) and for
liquidity hoarding (PM-138).  The functions are re-exported by
:mod:`unde.analytic`.

Each function says whether its result is a formula of the source or a
calculation made here.
"""

from __future__ import annotations

import math
from fractions import Fraction

__all__ = [
    "coordination_threshold_bounds", "coordination_threshold_hierarchy", "coordination_threshold_lattice",
    "coordination_threshold_regions", "hoarding_liquidity_buffer", "hoarding_repo_liabilities",
    "hoarding_tipping_degree",
]


# ------------------------------------------------------- coordination game
def coordination_threshold_lattice(dimensions: int, reach: int = 1, nearest_only: bool = False) -> Fraction:
    """Contagion threshold of an infinite lattice: the largest q at which
    action 1 can spread from a finite group to everybody by best replies.

    Source: Morris (2000), Sec. 3.  With ``nearest_only`` (Example 2: each
    player interacts with the 2 m players that differ by one step in one
    dimension) it is 1 / (2 m).  Otherwise (Example 3: all players at most
    ``reach`` = n steps away in every dimension) it is
    n (2n + 1)^(m - 1) / ((2n + 1)^m - 1); Table 1 of the source lists 1/2,
    3/8, 9/26 for n = 1 and m = 1, 2, 3."""
    m, n = int(dimensions), int(reach)
    if m < 1 or n < 1:
        raise ValueError("dimensions and reach must be at least 1")
    if nearest_only:
        return Fraction(1, 2 * m)
    side = 2 * n + 1
    return Fraction(n * side ** (m - 1), side**m - 1)


def coordination_threshold_regions(region_size: int) -> Fraction:
    """Contagion threshold 1 / (m + 1) of regions of m players on a line, every
    player interacting with all others of its region and with one player of
    each neighbouring region.  Source: Morris (2000), Example 4."""
    if int(region_size) < 1:
        raise ValueError("a region has at least one player")
    return Fraction(1, int(region_size) + 1)


def coordination_threshold_hierarchy(subordinates: int) -> Fraction:
    """Contagion threshold 1 / (m + 1) of a hierarchy in which every player
    has m >= 2 subordinates and, but for the root, one superior.  Source:
    Morris (2000), Example 5."""
    if int(subordinates) < 2:
        raise ValueError("the source's hierarchy has at least two subordinates per player")
    return Fraction(1, int(subordinates) + 1)


def coordination_threshold_bounds(most_neighbours: int) -> tuple[Fraction, Fraction]:
    """Bounds on the contagion threshold of any (infinite, connected) network
    in which nobody has more than ``most_neighbours`` neighbours: at least
    1 / M (Morris 2000, Corollary 3) and at most 1/2 (Proposition 3)."""
    if int(most_neighbours) < 1:
        raise ValueError("needs at least one neighbour")
    return Fraction(1, int(most_neighbours)), Fraction(1, 2)


# -------------------------------------------------------- liquidity hoarding
def hoarding_repo_liabilities(collateral: float, reverse_repo: float, initial_haircut: float) -> float:
    """Repo liabilities when all collateral and all collateral received in
    reverse repos is used to borrow at the aggregate haircut h and no bank has
    a haircut of its own: L^R = (1 - h) A^C + A^RR.  Source: Gai, Haldane and
    Kapadia (2011), Eq. 4 with h_i = 0; 0.2 for the baseline of its Table 1."""
    return (1.0 - initial_haircut) * collateral + reverse_repo


def hoarding_liquidity_buffer(liquid: float, collateral: float, reverse_repo: float, initial_haircut: float,
                              haircut: float, own_haircut: float = 0.0, shock: float = 0.0) -> float:
    """What a bank can lose in interbank funding before it is short of
    liquidity: the left-hand side of the source's Eq. 1 without withdrawals
    and without new borrowing,
    A^L + (1 - h - h_i) A^C + (1 - h - h_i) / (1 - h) A^RR - L^R - epsilon_i,
    with L^R set by Eq. 4 at the initial haircut.  Without a haircut of the
    bank's own this is A^L - (h - initial h) A^C - epsilon_i (own algebra)."""
    available = (liquid + (1.0 - haircut - own_haircut) * collateral
                 + (1.0 - haircut - own_haircut) / (1.0 - haircut) * reverse_repo)
    return available - hoarding_repo_liabilities(collateral, reverse_repo, initial_haircut) - shock


def hoarding_tipping_degree(liquid: float, collateral: float, reverse_repo: float, interbank: float,
                            initial_haircut: float, haircut: float, withdrawn: float = 1.0) -> float:
    """Number of lenders and borrowers per bank below which one hoarding bank
    brings down a network in which every bank has the same balance sheet and
    exactly z lenders and z borrowers: hoarding spreads to all for z below
    this value and to nobody for z above it.

    Source: Gai, Haldane and Kapadia (2011), Eq. 3,
    z < A^IB / (A^L + (1 - h) A^C + A^RR - L^R), for full withdrawal; 7.5 for
    the baseline and 15 when the haircut rises from 0.1 to 0.2 (Secs. 4.1 and
    4.2).  The factor ``withdrawn`` for partial withdrawal follows from Eq. 1
    in the same way (own algebra).  Infinite when the buffer is not positive:
    every bank is then short of liquidity before anybody withdraws."""
    buffer = hoarding_liquidity_buffer(liquid, collateral, reverse_repo, initial_haircut, haircut)
    if buffer <= 1e-12 * (abs(liquid) + 2.0 * abs(collateral) + 2.0 * abs(reverse_repo)):
        return math.inf
    return withdrawn * interbank / buffer
