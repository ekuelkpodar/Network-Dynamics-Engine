"""Verification of the fibre bundle (PM-079) on engine E7.

Source: Pradhan, Hansen, Chakrabarti, Rev. Mod. Phys. 82, 499 (2010),
arXiv:0808.1375v3.  Equation numbers are the source's.
"""

from __future__ import annotations

import math

import networkx as nx
import numpy as np
import pytest

from unde import analytic, ensemble, simulate
from unde.engines.e7_fiber import local_load_factors
from unde.substrates import barabasi_albert, complete, erdos_renyi, lattice, path, ring, star
from unde.substrates.static import StaticGraph

N_LARGE = 400_000


@pytest.fixture(scope="module")
def large() -> StaticGraph:
    return ring(N_LARGE)


def test_equal_sharing_follows_the_recursion_exactly() -> None:
    """Eq. 6, N_{t+1} = N [1 - P(F / N_t)], evaluated for the thresholds a run
    actually drew: after every step the number of intact fibres is the number
    of thresholds above F / N_t.  Exact, step by step, including runs that end
    in complete failure."""
    g = ring(5000)
    n = g.n_nodes
    for seed, stress in [(0, 0.05), (1, 0.2), (2, 0.24), (3, 0.25), (4, 0.26), (5, 0.4)]:
        r = simulate("PM-079", g, stress=stress, seed=seed)
        thr = r.node["threshold"]
        expected = [n]
        while True:
            if expected[-1] == 0:
                break
            nxt = int(np.count_nonzero(thr > stress * n / expected[-1]))
            if nxt == expected[-1]:
                break
            expected.append(nxt)
        got = r.series["intact"].astype(int).tolist()
        # the run records one more row when it ends on a step that breaks nothing
        assert got[: len(expected)] == expected
        assert all(x == expected[-1] for x in got[len(expected):])
        assert r.scalars["n_steps"] == len(expected) - 1
        assert r.scalars["surviving_fraction"] == expected[-1] / n
        assert r.stop_reason == "absorbed"


def _amplification(stress: float, u: float, dist: str, scale: float, index: float) -> float:
    """1 / (1 - f'(U)) for the map f(U) = 1 - P(stress / U): how much an error in
    the threshold distribution is magnified in the fixed point."""
    x = stress / u
    if dist == "uniform":
        density = 1.0 / scale
    else:
        density = index / scale * (x / scale) ** (index - 1) * math.exp(-((x / scale) ** index))
    return 1.0 / (1.0 - density * stress / u**2)


@pytest.mark.parametrize("stress", [0.05, 0.1, 0.2, 0.24])
def test_equal_sharing_fixed_point_uniform(large: StaticGraph, stress: float) -> None:
    """Eqs. 13-14 for thresholds uniform on [0, 1]: the bundle ends with a
    fraction U* = 1/2 + (1/4 - sigma)^(1/2) of its fibres, each under the stress
    x* = 1/2 - (1/4 - sigma)^(1/2).

    Tolerance: the drawn thresholds differ from the uniform distribution by at
    most 2 / sqrt(N) in cumulative probability, except with probability
    2 exp(-8) < 0.001 (Kolmogorov-Smirnov bound); the fixed point magnifies
    that by 1 / (1 - sigma / U*^2)."""
    r = simulate("PM-079", large, stress=stress, seed=11)
    u_star = 0.5 + math.sqrt(0.25 - stress)
    assert analytic.fiber_bundle_surviving_fraction(stress) == pytest.approx(u_star)
    tol = 2.0 / math.sqrt(N_LARGE) * _amplification(stress, u_star, "uniform", 1.0, 1.0)
    u = r.scalars["surviving_fraction"]
    assert abs(u - u_star) < tol
    x_star = 0.5 - math.sqrt(0.25 - stress)
    assert abs(r.scalars["largest_stress"] - x_star) < tol * stress / u_star**2 * 1.01
    assert r.scalars["largest_stress"] == pytest.approx(stress / u)
    assert r.scalars["collapsed"] == 0


def test_equal_sharing_critical_stress(large: StaticGraph) -> None:
    """sigma_c = 1/4 (text after Eq. 14): just below it the bundle holds with
    more than half its fibres (U*(sigma_c) = 1/2), just above it every fibre
    breaks.  The strength of a bundle of N fibres fluctuates by about N^(-2/3)
    (0.002 here), far less than the 0.01 on either side."""
    for seed in range(5):
        below = simulate("PM-079", large, stress=0.24, seed=seed)
        assert below.scalars["collapsed"] == 0 and below.scalars["surviving_fraction"] > 0.5
        above = simulate("PM-079", large, stress=0.26, seed=seed)
        assert above.scalars["collapsed"] == 1 and above.scalars["surviving_fraction"] == 0.0
    # the threshold scale only sets the unit of load
    scaled = simulate("PM-079", large, stress=0.48, threshold_scale=2.0, seed=0)
    assert scaled.scalars["n_broken"] == simulate("PM-079", large, stress=0.24, seed=0).scalars["n_broken"]
    assert analytic.fiber_bundle_critical_stress("uniform", 2.0) == 0.5


@pytest.mark.parametrize("index", [5.0, 10.0])
def test_equal_sharing_weibull(large: StaticGraph, index: float) -> None:
    """Weibull thresholds (Eq. 2, with the two indices of Fig. 2).  The critical
    load is the maximum of x (1 - P(x)) (Eqs. 3-4), which for Eq. 2 is
    x_r (rho e)^(-1/rho); checked here against a direct numerical maximum, and
    the run against the fixed point of Eq. 8 below it and complete failure
    above it.  Tolerance as in the uniform test."""
    xs = np.linspace(0.0, 3.0, 3_000_001)
    crit = analytic.fiber_bundle_critical_stress("weibull", 1.0, index)
    assert crit == pytest.approx(float(np.max(xs * np.exp(-(xs**index)))), rel=1e-9)
    for share in (0.5, 0.9):
        stress = share * crit
        u_star = analytic.fiber_bundle_surviving_fraction(stress, "weibull", 1.0, index)
        assert u_star == pytest.approx(math.exp(-((stress / u_star) ** index)), abs=1e-12)  # Eq. 8 at rest
        r = simulate("PM-079", large, stress=stress, thresholds="weibull", weibull_index=index, seed=3)
        tol = 2.0 / math.sqrt(N_LARGE) * _amplification(stress, u_star, "weibull", 1.0, index)
        assert abs(r.scalars["surviving_fraction"] - u_star) < tol
    r = simulate("PM-079", large, stress=1.05 * crit, thresholds="weibull", weibull_index=index, seed=3)
    assert r.scalars["collapsed"] == 1
    assert analytic.fiber_bundle_surviving_fraction(1.05 * crit, "weibull", 1.0, index) == 0.0


def test_local_sharing_worked_by_hand() -> None:
    """The load concentration factor K_i = 1 + sum over broken clusters next to
    i of (fibres in the cluster) / (intact fibres next to the cluster) (Sec. V.D.1).

    * Path 0-1-2-3-4-5 with 1, 2 and 4 broken: the cluster {1, 2} gives 2/2 to
      each of 0 and 3; the cluster {4} gives 1/2 to each of 3 and 5.
    * Triangle with two broken: the intact fibre touches the one cluster through
      two links and takes its load once: 1 + 2/1.
    * Star with the hub broken: each of the 5 leaves takes 1/5.
    * Star with all leaves broken: five clusters of one, each with the hub as its
      only intact neighbour: 1 + 5.
    In each case the factors of the intact fibres add up to the number of fibres."""
    def factors(g: StaticGraph, broken: list[int]) -> np.ndarray:
        mask = np.zeros(g.n_nodes, np.bool_)
        mask[broken] = True
        return np.asarray(local_load_factors(g.indptr, g.indices, mask))

    assert factors(path(6), [1, 2, 4]).tolist() == [2.0, 0.0, 0.0, 2.5, 0.0, 1.5]
    assert factors(complete(3), [1, 2]).tolist() == [3.0, 0.0, 0.0]
    assert factors(star(6), [0]).tolist() == pytest.approx([0.0, 1.2, 1.2, 1.2, 1.2, 1.2])
    assert factors(star(6), [1, 2, 3, 4, 5]).tolist() == [6.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert factors(ring(7), []).tolist() == [1.0] * 7


def test_local_sharing_on_a_ring_matches_eq_229() -> None:
    """Eq. 229: on a ring, an intact fibre with n_l broken fibres in a row on its
    left and n_r on its right carries (F / N) (1 + (n_l + n_r) / 2).  Checked on
    the final state of runs, together with: every intact fibre is below its
    threshold, every broken one was at or above it when it broke, and the
    stresses of the intact fibres add up to the whole load."""
    n = 3000
    g = ring(n)
    for seed, stress in [(0, 0.03), (1, 0.06), (2, 0.09)]:
        r = simulate("PM-079", g, stress=stress, sharing="local", seed=seed)
        broken = r.node["final_state"] == 1
        assert 0 < broken.sum() < n
        expected = np.zeros(n)
        for i in np.flatnonzero(~broken):
            n_l = 0
            while broken[(i - 1 - n_l) % n]:
                n_l += 1
            n_r = 0
            while broken[(i + 1 + n_r) % n]:
                n_r += 1
            expected[i] = stress * (1.0 + 0.5 * (n_l + n_r))
        assert np.allclose(r.node["stress"], expected, rtol=1e-12, atol=0.0)
        assert np.all(r.node["threshold"][~broken] > r.node["stress"][~broken])
        assert r.node["stress"].sum() == pytest.approx(stress * n, rel=1e-12)
        assert np.all(np.isnan(r.node["broken_step"]) == ~broken)


def _reference_local(g: StaticGraph, thr: np.ndarray, stress: float) -> np.ndarray:
    """Independent implementation of the local sharing cascade with NetworkX:
    the step at which each fibre breaks (nan if it never does)."""
    graph = nx.Graph()
    graph.add_nodes_from(range(g.n_nodes))
    rows = np.repeat(np.arange(g.n_nodes), np.diff(g.indptr))
    graph.add_edges_from(zip(rows.tolist(), g.indices.tolist(), strict=True))
    broken: set[int] = set()
    when = np.full(g.n_nodes, np.nan)
    step = 0
    while True:
        step += 1
        factor = dict.fromkeys(graph.nodes, 1.0)
        for cluster in nx.connected_components(graph.subgraph(broken)):
            border = {v for u in cluster for v in graph[u] if v not in broken}
            for v in border:
                factor[v] += len(cluster) / len(border)
        new = [i for i in graph.nodes if i not in broken and thr[i] <= stress * factor[i]]
        if not new:
            return when
        broken.update(new)
        when[new] = step


@pytest.mark.parametrize(("name", "stress", "collapses"), [
    ("er", 0.12, False), ("er", 0.2, False), ("ba", 0.15, False), ("ba", 0.3, True),
    ("lattice", 0.1, False), ("lattice", 0.2, False), ("lattice", 0.3, True),
])
def test_local_sharing_matches_reference_implementation(name: str, stress: float, collapses: bool) -> None:
    """The step at which every fibre breaks equals that of an independent
    NetworkX implementation of Sec. V.D.1 run on the same thresholds, on a
    random graph (with isolated nodes and several components), a scale-free
    graph and a square lattice, for partial and for complete failure."""
    g = {"er": erdos_renyi(400, 3.0, seed=5), "ba": barabasi_albert(400, 2, seed=5),
         "lattice": lattice([20, 20], periodic=True)}[name]
    for seed in range(4):
        r = simulate("PM-079", g, stress=stress, sharing="local", seed=seed)
        ref = _reference_local(g, r.node["threshold"], stress)
        assert np.array_equal(r.node["broken_step"], ref, equal_nan=True)
        assert bool(r.scalars["collapsed"]) is collapses
        assert bool(np.isfinite(ref).all()) is collapses


def test_local_sharing_is_weaker_than_equal_sharing_on_a_ring() -> None:
    """Sec. IV.A: with local sharing on a ring the load a bundle can hold does not
    grow in proportion to N; the estimate F = 2N / ln N (Eq. 241) is stated to
    be an overestimate.  For N = 20000 that is 0.202 per fibre.  At 0.21 per
    fibre (above the overestimate, below the 1/4 that equal sharing holds)
    every one of 20 bundles with local sharing fails completely, and every one
    with equal sharing holds."""
    n = 20_000
    g = ring(n)
    assert 2.0 / math.log(n) < 0.21 < 0.25
    local = ensemble("PM-079", g, stress=0.21, sharing="local", n=20, seed=1)
    assert np.all(local.scalars["collapsed"] == 1)
    equal = ensemble("PM-079", g, stress=0.21, sharing="equal", n=20, seed=1)
    assert np.all(equal.scalars["collapsed"] == 0)
    assert abs(equal.scalars["surviving_fraction"].mean() - (0.5 + math.sqrt(0.04))) < 0.02
