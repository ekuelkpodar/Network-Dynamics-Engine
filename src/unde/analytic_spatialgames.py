"""Exact results for the public goods game on networks (PM-115).  The
functions are re-exported by :mod:`unde.analytic`.

Source: F. C. Santos, M. D. Santos and J. M. Pacheco, 'Social diversity
promotes the emergence of cooperation in public goods games', Nature 454,
213-216 (2008), with its Methods and Supplementary Information.  Each function
names the equation it implements.  The functions that take a network work on
dense arrays, node by node, and are meant for small cases: they follow the
source's formulas literally and share no code with the engine.
"""

from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]

__all__ = [
    "public_goods_all_cooperator_wealth", "public_goods_double_star_thresholds",
    "public_goods_pair_bound", "public_goods_payoffs", "public_goods_renormalised_factor",
    "public_goods_star_payoffs", "public_goods_star_threshold",
]


def _neighbours(adjacency: Any) -> list[list[int]]:
    a = np.asarray(adjacency)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("the adjacency matrix must be square")
    if not np.array_equal(a != 0, (a != 0).T):
        raise ValueError("the network must be undirected")
    return [[int(j) for j in np.flatnonzero(a[i]) if j != i] for i in range(a.shape[0])]


def _each_game(contribution: str, cost: float, degree: int) -> float:
    if contribution == "per-game":
        return cost
    if contribution == "per-individual":
        return cost / (degree + 1)
    raise ValueError("contribution must be 'per-game' or 'per-individual'")


def public_goods_payoffs(adjacency: Any, cooperating: Any, enhancement: float, cost: float = 1.0,
                         contribution: str = "per-individual") -> Floats:
    """Accumulated payoff of every node (Santos, Santos and Pacheco, Methods).

    The group centred on x holds x and its k_x neighbours.  Member y gets
    from it ``r / (k_x + 1) * sum over the members i of c_i s_i - c_y s_y``
    with s = 1 for a cooperator and 0 for a defector, and c_i the amount i
    pays per game: ``cost`` (per-game) or ``cost / (k_i + 1)``
    (per-individual, the source's displayed equation).  A node's payoff is
    the sum over the k + 1 groups it belongs to.
    """
    nb = _neighbours(adjacency)
    s = np.asarray(cooperating, np.float64).ravel()
    n = len(nb)
    if s.size != n:
        raise ValueError("one strategy per node is needed")
    pays = [_each_game(contribution, float(cost), len(nb[i])) * s[i] for i in range(n)]
    out = np.zeros(n)
    for x in range(n):
        members = [x, *nb[x]]
        share = float(enhancement) * sum(pays[i] for i in members) / len(members)
        for y in members:
            out[y] += share - pays[y]
    return out


def public_goods_pair_bound(adjacency: Any, x: int, y: int, enhancement: float, cost: float = 1.0,
                            contribution: str = "per-individual") -> float:
    """The largest difference the payoffs of nodes ``x`` and ``y`` can have,
    by trying every assignment of strategies to all nodes (2^N of them; small
    networks only).  This is the normalisation M of the source's Methods read
    for one pair: 'the maximum possible difference between the payoffs of x
    and y'.
    """
    n = np.asarray(adjacency).shape[0]
    if n > 16:
        raise ValueError("at most 16 nodes: every assignment of strategies is tried")
    best = 0.0
    for s in product((0.0, 1.0), repeat=n):
        p = public_goods_payoffs(adjacency, s, enhancement, cost, contribution)
        best = max(best, abs(float(p[x] - p[y])))
    return best


def public_goods_renormalised_factor(enhancement: float, mean_degree: float) -> float:
    """The renormalised enhancement factor η = r / (z + 1) of the source's
    Fig. 2, z being the average degree.  In an infinite well-mixed population
    with groups of z + 1 the change from defection to cooperation is at η = 1.
    """
    return float(enhancement) / (float(mean_degree) + 1.0)


def public_goods_star_payoffs(n: int, enhancement: float, cost: float = 1.0) -> tuple[float, float]:
    """Payoffs (centre, leaf) on a star of ``n`` nodes whose centre is the
    only cooperator, with a fixed cost per individual (Supplementary
    Information, 'Cooperators and Defectors on the star(s)'):
    centre ``r c / n^2 + (n - 1) r c / (2 n) - c``, leaf
    ``r c / n^2 + r c / (2 n)``.
    """
    if n < 2:
        raise ValueError("a star has at least two nodes")
    r, c = float(enhancement), float(cost)
    return r * c / n**2 + (n - 1) * r * c / (2 * n) - c, r * c / n**2 + r * c / (2 * n)


def public_goods_star_threshold(n: int, leaf_group: int = 2) -> float:
    """The enhancement factor above which a lone cooperator on the centre of
    a star earns more than its defecting leaves, with a fixed cost per
    individual: ``r > k / (1 - 2 / n)`` (Supplementary Information).

    ``n`` counts the centre and its leaves.  ``leaf_group`` is k, the size of
    a leaf's own group: 2 on a plain star, more on the generalised star in
    which every leaf has k - 1 links in all (one to the centre, the others to
    defectors outside the star).
    """
    if n < 3:
        raise ValueError("the centre needs at least two leaves")
    if leaf_group < 2:
        raise ValueError("a leaf's group holds at least the leaf and the centre")
    return leaf_group / (1.0 - 2.0 / n)


def public_goods_double_star_thresholds(n: int, m: int, leaf_group: int = 2) -> tuple[float, float]:
    """The two enhancement factors (α, β) of the double star (Supplementary
    Information and Fig. 3a), with a fixed cost per individual.

    Two linked centres: the left one with ``n`` - 2 leaves (its group has
    ``n`` members), the right one with ``m`` - 2 leaves; every left leaf has
    a group of ``leaf_group`` = k members.  The left centre is the only
    cooperator.  It earns more than the right centre when
    ``r > α = k n / (n - 2)``, and more than its own leaves when
    ``r > β = k m n / (k + m (n - 3))``.
    """
    if n < 4 or m < 2:
        raise ValueError("the left star needs at least two leaves and the right star a centre")
    k = float(leaf_group)
    return k * n / (n - 2.0), k * m * n / (k + m * (n - 3.0))


def public_goods_all_cooperator_wealth(adjacency: Any, enhancement: float, cost: float = 1.0,
                                       contribution: str = "per-individual") -> float:
    """Total payoff of a population in which everybody cooperates: every unit
    paid comes back multiplied by r, so the total is (r - 1) times all that
    is paid: ``(r - 1) c N`` with a fixed cost per individual and
    ``(r - 1) c (N + 2 L)`` with a fixed cost per game (N nodes, L links).
    Follows from the payoff definition of the source's Methods; the wealth
    distributions of its Fig. 4 are the node payoffs of this state.
    """
    nb = _neighbours(adjacency)
    paid = sum(_each_game(contribution, float(cost), len(k)) * (len(k) + 1) for k in nb)
    return (float(enhancement) - 1.0) * paid
