"""Reference values for shortest-path percolation (PM-393).

M. Kim and F. Radicchi, 'Shortest-path percolation on random networks',
Phys. Rev. Lett. 133 (2024) 047402 (arXiv:2402.06753v2).
"""

from __future__ import annotations

import math

__all__ = ["er_bond_threshold", "spp_critical_point", "spp_demand_exponents"]


def er_bond_threshold(mean_degree: float) -> float:
    """Fraction of randomly removed edges at which an Erdos-Renyi graph of mean degree
    k loses its giant component, 1 - 1/k; the C = 1 shortest-path percolation model is
    ordinary bond percolation and has this threshold."""
    if mean_degree <= 1.0:
        raise ValueError("there is no giant component to lose for k <= 1")
    return 1.0 - 1.0 / mean_degree


def spp_critical_point(budget: float) -> float:
    """Table I: p_c for k = 4 and C = 1, 2, 3 or infinity (any C above 3 is taken as
    infinite, as for C = N, N^(1/3) and log N in the source)."""
    table = {1: 0.750, 2: 0.701, 3: 0.682}
    if budget < 1:
        raise ValueError("the budget must be at least one")
    return table.get(int(budget), 0.646) if budget <= 3 else 0.646


def spp_demand_exponents(budget: float) -> tuple[float, float]:
    """Fig. 4: the number of demands t scales with N as N^theta.  For finite C both
    entries are theta = 2.01; for infinite C, (theta-, theta+) = (0.86, 2.07), the first
    holding up to the kink t_c(N) at the transition and the second after it."""
    return (2.01, 2.01) if budget <= 3 and math.isfinite(budget) else (0.86, 2.07)
