"""PM-393, shortest-path percolation.

Checked against M. Kim and F. Radicchi, 'Shortest-path percolation on
random networks', arXiv:2402.06753v2 (Phys. Rev. Lett. 133 (2024)
047402): the reduction to bond percolation for C = 1, the critical
points of Table I, the abrupt infinite-C transition and the scaling of
the number of demands of Fig. 4.  The source's graphs are far larger
(2^20 nodes and more), so the critical points are checked as
pseudocritical points of a 2^12-node graph with the finite-size shifts
the source reports.
"""

from __future__ import annotations

import math

import numpy as np

from unde import simulate
from unde.analytic_spp import er_bond_threshold, spp_critical_point, spp_demand_exponents
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-393")


def _runs(n: int, **params: float) -> list[dict[str, float]]:
    return [simulate(MODEL, None, params, seed=s).scalars for s in range(n)]


def test_a_budget_of_one_is_ordinary_bond_percolation() -> None:
    """C = 1 removes one uniformly random existing edge per supplied demand, so the
    transition is at 1 - 1/k and is smooth."""
    assert er_bond_threshold(4.0) == 0.75 == spp_critical_point(1)
    runs = _runs(6, budget=1)
    p_c = float(np.mean([r["pseudocritical_p"] for r in runs]))
    # p_c(N) approaches p_c from below for finite C
    assert -0.04 < p_c - 0.75 < 0.005, p_c
    assert max(r["largest_jump"] for r in runs) < 0.08
    # every edge removed is a single-link route, so P follows the giant component of an
    # Erdos-Renyi graph of mean degree k (1 - p): S = 1 - exp(-k (1 - p) S)
    run = simulate(MODEL, None, {"budget": 1}, seed=1)
    strength = np.asarray(run.series["percolation strength"])
    p = np.asarray(run.t)
    for removed in (0.2, 0.4, 0.6):
        giant = 0.5
        for _ in range(500):
            giant = 1.0 - math.exp(-4.0 * (1.0 - removed) * giant)
        measured = strength[np.argmin(np.abs(p - removed))]
        assert abs(measured - giant) < 0.02, (removed, measured, giant)


def test_the_critical_point_falls_with_the_budget() -> None:
    """Table I: p_c = 0.750, 0.701 and 0.682 for C = 1, 2 and 3."""
    found = {}
    for budget in (1, 2, 3):
        runs = _runs(8, budget=budget)
        found[budget] = float(np.median([r["pseudocritical_p"] for r in runs]))
        assert -0.04 < found[budget] - spp_critical_point(budget) < 0.01, (budget, found)
    assert found[1] > found[2] > found[3]


def test_an_unlimited_budget_shatters_the_network_abruptly() -> None:
    """Infinite C: a sharper transition (larger single-edge drops of P) at p_c = 0.646,
    approached from above as N grows (b < 0 in the source's fit)."""
    assert spp_critical_point(1e9) == 0.646
    by_size, jumps = {}, {}
    for n in (1024, 4096, 16384):
        runs = _runs(4, nodes=n, max_removed=0.75)
        by_size[n] = float(np.mean([r["pseudocritical_p"] for r in runs]))
        jumps[n] = float(np.mean([r["largest_jump"] for r in runs]))
        assert jumps[n] > 0.07, (n, jumps)
    assert by_size[1024] > by_size[4096] > by_size[16384] > 0.646
    assert by_size[16384] - 0.646 < 0.03
    bond = float(np.mean([r["largest_jump"] for r in _runs(4, budget=1)]))
    assert bond < 0.5 * jumps[4096], (bond, jumps)
    # after the transition the giant is gone, leaving many clusters of similar size
    run = simulate(MODEL, None, {"max_removed": 0.75}, seed=2)
    assert run.scalars["percolation_strength"] < 0.05


def test_the_number_of_demands_scales_as_the_source_says() -> None:
    """Fig. 4: t ~ N^2 for finite C; for infinite C the transition comes after only
    t_c ~ N^0.86 demands."""
    finite, infinite = spp_demand_exponents(1), spp_demand_exponents(math.inf)
    assert finite == (2.01, 2.01) and infinite == (0.86, 2.07)
    demands = {n: float(np.mean([r["demands"] for r in _runs(4, nodes=n, budget=1,
                                                                 max_removed=0.5)]))
               for n in (1024, 2048)}
    theta = math.log(demands[2048] / demands[1024]) / math.log(2.0)
    assert abs(theta - 2.0) < 0.1, theta
    kink = {n: float(np.mean([r["pseudocritical_demands"] for r in _runs(6, nodes=n,
                                                                          max_removed=0.75)]))
            for n in (1024, 4096)}
    theta_minus = math.log(kink[4096] / kink[1024]) / math.log(4.0)
    assert abs(theta_minus - 0.86) < 0.12, theta_minus
