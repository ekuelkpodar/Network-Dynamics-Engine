"""Results from A. Ambrus, M. Mobius and A. Szeidl, 'Consumption risk-sharing
in social networks' (working paper, November 2012; Amer. Econ. Rev. 104
(2014) 149-182), for PM-425."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np
from scipy.optimize import linprog

__all__ = [
    "equal_sharing_feasible",
    "equal_sharing_supported",
    "perimeter",
    "perimeter_area_ratio",
    "two_island_threshold",
]


def perimeter(n: int, links: Sequence[tuple[int, int, float]], group: set[int]) -> float:
    """Eq. (1), c[F] = sum of c(i, j) over links with i in F and j outside F."""
    return float(sum(c for i, j, c in links if (i in group) != (j in group)))


def perimeter_area_ratio(n: int, links: Sequence[tuple[int, int, float]], group: set[int]) -> float:
    """a[F] = c[F] / |F| (Section 2.1)."""
    return perimeter(n, links, group) / len(group)


def equal_sharing_supported(n: int, links: Sequence[tuple[int, int, float]], support: float) -> bool:
    """Proposition 1: with endowment supports of common length S, equal sharing is
    implementable in every state iff a[F] >= (1 - |F|/|W|) S for every group F (checked by
    enumeration, so for small networks)."""
    for k in range(1, n):
        for f in combinations(range(n), k):
            if perimeter_area_ratio(n, links, set(f)) < (1 - k / n) * support - 1e-12:
                return False
    return True


def equal_sharing_feasible(e: Sequence[float], links: Sequence[tuple[int, int, float]]) -> bool:
    """Whether transfers with |t_ij| <= c(i, j) can give everyone the mean endowment in the
    state e (a linear feasibility problem)."""
    e = np.asarray(e, dtype=float)
    n, m = e.size, len(links)
    a = np.zeros((n, m))
    for k, (i, j, _) in enumerate(links):
        a[i, k], a[j, k] = 1.0, -1.0
    bounds = [(-c, c) for _, _, c in links]
    res = linprog(np.zeros(m), A_eq=a, b_eq=e - e.mean(), bounds=bounds, method="highs")
    return bool(res.status == 0)


def two_island_threshold(size: int, support: float) -> float:
    """Two islands of ``size`` agents joined by between-island capacity B in total: the
    group F = one island has a[F] = B / size, so Proposition 1 needs B >= size S / 2."""
    return size * support / 2
