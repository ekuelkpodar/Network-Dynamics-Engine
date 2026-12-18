"""Verification of PM-526, Kleinberg's hubs and authorities (J. ACM 46, 1999)."""

from __future__ import annotations

import numpy as np
import pytest

from unde import simulate
from unde.analytic_hits import hits_eigenvectors, hits_iterate, hits_principal
from unde.models.catalogue import SPECS
from unde.substrates import StaticGraph

M = next(s for s in SPECS if s.id == "PM-526")


def _graph(n: int, edges: list[tuple[int, int]]) -> StaticGraph:
    e = np.asarray(edges, np.int64)
    return StaticGraph.from_edges(n, e[:, 0], e[:, 1], directed=True)


def _dense(g: StaticGraph) -> np.ndarray:
    return np.asarray(g.to_scipy().toarray() != 0, np.float64)


def _core(hubs: range, auths: range) -> list[tuple[int, int]]:
    return [(h, a) for h in hubs for a in auths]


def _random(n: int, p: float, seed: int) -> StaticGraph:
    rng = np.random.default_rng(seed)
    edges = [(i, j) for i in range(n) for j in range(n) if i != j and rng.random() < p]
    return _graph(n, edges)


def test_iterate_converges_to_principal_eigenvectors() -> None:
    """Theorems 3.1-3.2: x_k and y_k converge to the principal eigenvectors of
    A^T A and A A^T; x_k is the direction of (A^T A)^(k-1) A^T z."""
    for seed in range(5):
        a = _dense(_random(40, 0.1, seed))
        x, y = hits_iterate(a, 300)
        xs, ys = hits_principal(a)
        assert np.allclose(x, xs, atol=1e-8) and np.allclose(y, ys, atol=1e-8)
        assert np.all(xs >= -1e-12) and np.all(ys >= -1e-12)
        x3, _ = hits_iterate(a, 3)
        v = np.linalg.matrix_power(a.T @ a, 2) @ a.T @ np.ones(40)
        assert np.allclose(x3, v / np.linalg.norm(v))


def test_engine_runs_iterate() -> None:
    """The engine's weights after k steps are Iterate(G, k)."""
    g = _random(30, 0.12, 7)
    a = _dense(g)
    for k in (1, 2, 5):
        r = simulate(M, g, {}, seed=0, max_steps=k)
        x, y = hits_iterate(a, k)
        assert np.allclose(r.node["authority"], x) and np.allclose(r.node["hub"], y)
    r = simulate(M, g, {}, seed=0)
    xs, ys = hits_principal(a)
    assert r.scalars["converged"]
    assert np.allclose(r.node["authority"], xs, atol=1e-9) and np.allclose(r.node["hub"], ys, atol=1e-9)


def test_dense_core_beats_large_in_degree() -> None:
    """Sec. 3 (Fig. 2): a densely linked set of hubs and authorities outweighs
    a page of larger in-degree whose citers point nowhere else.  Ten hubs
    link to ten authorities (in-degree 10 each); a popular page has in-degree
    15 from pages that link to nothing else."""
    edges = _core(range(0, 10), range(10, 20)) + [(21 + i, 20) for i in range(15)]
    g = _graph(36, edges)
    indeg = np.bincount([b for _, b in edges], minlength=36)
    assert indeg[20] > indeg[10:20].max()
    r = simulate(M, g, {}, seed=0)
    x, y = r.node["authority"], r.node["hub"]
    assert set(np.argsort(-x)[:10]) == set(range(10, 20))
    assert set(np.argsort(-y)[:10]) == set(range(0, 10))
    assert x[20] == pytest.approx(0.0, abs=1e-9)
    assert x[10:20] == pytest.approx(np.full(10, 1 / np.sqrt(10)))


def test_non_principal_eigenvector_finds_second_community() -> None:
    """Sec. 5: a second, smaller densely linked community appears in a
    non-principal eigenvector, while the principal one picks the larger."""
    edges = _core(range(0, 8), range(8, 16)) + _core(range(16, 21), range(21, 26))
    a = _dense(_graph(26, edges))
    vals, auth, hub = hits_eigenvectors(a, 2)
    assert vals[0] == pytest.approx(64.0) and vals[1] == pytest.approx(25.0)
    assert set(np.argsort(-auth[:, 0])[:8]) == set(range(8, 16))
    assert set(np.argsort(-auth[:, 1])[:5]) == set(range(21, 26))
    assert set(np.argsort(-hub[:, 1])[:5]) == set(range(16, 21))
