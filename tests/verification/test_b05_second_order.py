"""Verification of PM-431, Ren and Atkins's second-order consensus (Int. J.
Robust Nonlinear Control, 2007)."""

from __future__ import annotations

import numpy as np
import pytest

from unde import simulate
from unde.analytic_second_order import (
    ra_eigenvalues,
    ra_gamma_bound,
    ra_limit,
    ra_matrix_g,
    ra_matrix_l,
    ra_reaches_consensus,
)
from unde.models.catalogue import SPECS
from unde.run.config import InitSpec
from unde.substrates import StaticGraph

M = next(s for s in SPECS if s.id == "PM-431")


def _graph(n: int, hears: list[tuple[int, int]], directed: bool = True) -> StaticGraph:
    """``hears`` lists (j, i): information flows from j to i, as in the figures."""
    e = np.asarray(hears, np.int64)
    return StaticGraph.from_edges(n, e[:, 0], e[:, 1], directed=directed)


def _l(n: int, hears: list[tuple[int, int]]) -> np.ndarray:
    a = np.zeros((n, n))
    for j, i in hears:
        a[i, j] = 1.0
    return ra_matrix_l(a)


FIG8 = [(0, 3), (0, 1), (1, 2)]  # A1 -> A4, A1 -> A2, A2 -> A3
FIG10 = [*FIG8, (2, 0)]  # plus A3 -> A1
FIG6 = [(0, 1), (1, 2), (2, 3), (3, 0)]  # a connected undirected graph (a ring)


def test_eigenvalues_of_g_follow_equation_eight() -> None:
    """Eq. (8): the eigenvalues of G are (gamma mu +- sqrt(gamma^2 mu^2 +
    4 mu)) / 2 over the eigenvalues mu of L."""
    rng = np.random.default_rng(1)
    for _ in range(5):
        a = (rng.random((6, 6)) < 0.4).astype(float)
        np.fill_diagonal(a, 0.0)
        lm = ra_matrix_l(a)
        for gamma in (0.4, 1.0, 2.5):
            want = [v for mu in np.linalg.eigvals(lm) for v in ra_eigenvalues(complex(mu), gamma)]
            got = np.linalg.eigvals(ra_matrix_g(lm, gamma))
            # same multiset of roots: same characteristic polynomial
            assert np.allclose(np.poly(got), np.poly(want), atol=1e-8)


def test_figure_ten_needs_large_gamma() -> None:
    """Case 5 (Figs. 10-12): with a spanning tree, gamma = 1 reaches consensus
    but gamma = 0.4 does not.  Theorem 4.2's bound (Eq. 11) is sufficient:
    every gamma above it works, and the true threshold lies at or below it."""
    lm = _l(4, FIG10)
    assert ra_reaches_consensus(lm, 1.0) and not ra_reaches_consensus(lm, 0.4)
    bound = ra_gamma_bound(lm)
    assert all(ra_reaches_consensus(lm, bound * f) for f in (1.001, 1.5, 3.0))
    lo, hi = 0.4, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if ra_reaches_consensus(lm, mid) else (mid, hi)
    assert hi <= bound
    g = _graph(4, FIG10)
    ok = simulate(M, g, {"gamma": 1.0}, seed=0)
    assert ok.stop_reason == "absorbed" and ok.scalars["agreed"] and ok.scalars["predicted_consensus"]
    bad = simulate(M, g, {"gamma": 0.4}, seed=0, max_steps=4000)
    assert not bad.scalars["agreed"] and not bad.scalars["predicted_consensus"]
    assert bad.scalars["position_spread"] > 1.0  # the oscillation grows (Fig. 12)


def test_leader_follower_converges_for_any_gamma() -> None:
    """Case 4 (Figs. 8-9) and Lemma 4.2: real eigenvalues of L, so consensus
    for any gamma > 0; the leader A1 starts at rest at 0, so all end at 0."""
    lm = _l(4, FIG8)
    assert np.allclose(np.linalg.eigvals(lm).imag, 0.0) and ra_gamma_bound(lm) == 0.0
    for gamma in (0.1, 0.4, 1.0):
        assert ra_reaches_consensus(lm, gamma)
        r = simulate(M, _graph(4, FIG8), {"gamma": gamma, "dt": 0.1}, seed=0)
        assert r.scalars["agreed"]
        assert r.node["position"] == pytest.approx(np.zeros(4), abs=1e-6)


def test_consensus_values_of_lemmas() -> None:
    """Lemma 4.1: x -> 1 p^T x(0) + t 1 p^T z(0), z -> 1 p^T z(0); on the
    undirected ring (Case 3, Fig. 7) p is uniform, so z -> 0.15.  Lemma 4.6
    and Theorem 4.3: with damping alpha, x -> 1 p^T x(0) + (1 / alpha) 1 p^T
    z(0) and z -> 0."""
    g = _graph(4, FIG6, directed=False)
    lm = _l(4, FIG6 + [(i, j) for j, i in FIG6])
    r = simulate(M, g, {}, seed=0)
    x0, z0 = 0.2 * np.arange(4), 0.1 * np.arange(4)
    x_lim, z_lim = ra_limit(lm, x0, z0, float(r.t[-1]))
    assert r.node["velocity"] == pytest.approx(np.full(4, 0.15), abs=1e-7)
    assert r.node["position"] == pytest.approx(x_lim, abs=1e-6)
    lm10 = _l(4, FIG10)
    for alpha in (0.5, 2.0):
        r = simulate(M, _graph(4, FIG10), {"alpha": alpha, "gamma": 1.0}, seed=0,
                     initial=InitSpec(mode="values", values=[0.0, 0.2, 0.4, 0.6]))
        x_lim, z_lim = ra_limit(lm10, x0, z0, 0.0, alpha)
        assert ra_reaches_consensus(lm10, 1.0, alpha) and r.scalars["agreed"]
        assert r.node["position"] == pytest.approx(x_lim, abs=1e-6)
        assert r.node["velocity"] == pytest.approx(z_lim, abs=1e-7)


def test_no_spanning_tree_no_consensus() -> None:
    """Theorem 4.1 and Case 1 (Figs. 2-3): without a spanning tree the group
    splits; with separated pairs each pair agrees but not the group."""
    pairs = [(0, 1), (1, 0), (2, 3), (3, 2)]
    lm = _l(4, pairs)
    assert not ra_reaches_consensus(lm, 1.0)
    r = simulate(M, _graph(4, pairs), {}, seed=0, max_steps=800)
    v = r.node["velocity"]
    assert not r.scalars["agreed"]
    assert v[0] == pytest.approx(v[1], abs=1e-6) and v[2] == pytest.approx(v[3], abs=1e-6)
    assert abs(v[0] - v[2]) > 0.1
