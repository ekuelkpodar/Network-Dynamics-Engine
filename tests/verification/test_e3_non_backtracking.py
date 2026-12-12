"""Verification of PM-167 Non-backtracking random walk (linear rule of engine
E3 with ``no_return``).

Source: Alon, Benjamini, Lubetzky, Sodin, 'Non-backtracking random walks mix
faster', Commun. Contemp. Math. 9, 585 (2007), read as arXiv:math/0610550v1.
The walk is a Markov chain on the directed edges: the first step goes to any
neighbour of the start, and from (u, v) the walk moves to (v, w), w != u, with
probability 1 / (deg(v) - 1) (Sec. 1.2).  Equation numbers are those of the
preprint.
"""

from __future__ import annotations

from fractions import Fraction
from math import log, sqrt

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.special import eval_chebyu
from scipy.stats import chisquare

from unde import analytic, ensemble, simulate
from unde.substrates import complete, random_regular
from unde.substrates.static import StaticGraph

# eight nodes with two to four neighbours each, loops of several lengths
_EDGES = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3), (5, 6), (6, 7), (7, 0), (1, 6), (4, 7)]
_PETERSEN = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 5), (1, 6), (2, 7), (3, 8), (4, 9),
             (5, 7), (7, 9), (9, 6), (6, 8), (8, 5)]


def _graph(edges: list[tuple[int, int]]) -> StaticGraph:
    n = 1 + max(max(e) for e in edges)
    return StaticGraph.from_edges(n, [a for a, _ in edges], [b for _, b in edges])


def _prism(n: int) -> StaticGraph:
    """Two rings of n nodes joined rung by rung: 3-regular, not bipartite for odd n."""
    edges = [(i, (i + 1) % n) for i in range(n)] + [(n + i, n + (i + 1) % n) for i in range(n)]
    return _graph(edges + [(i, n + i) for i in range(n)])


def _neighbours(g: StaticGraph) -> list[list[int]]:
    return [[int(v) for v in g.indices[g.indptr[u]:g.indptr[u + 1]]] for u in range(g.n_nodes)]


def _exact(nb: list[list[int]], start: int, steps: int) -> list[dict[int, Fraction]]:
    """Exact distribution of the walker's node after 0..steps steps, by
    following every allowed walk with exact fractions.  Written from the
    source's definition alone; shares nothing with the engine."""
    out: list[dict[int, Fraction]] = [{} for _ in range(steps + 1)]

    def go(node: int, previous: int, k: int, weight: Fraction) -> None:
        out[k][node] = out[k].get(node, Fraction(0)) + weight
        if k == steps:
            return
        options = [v for v in nb[node] if v != previous]
        for v in options:
            go(v, node, k + 1, weight / len(options))

    go(start, -1, 0, Fraction(1))
    return out


def _count_walks(nb: list[list[int]], steps: int) -> NDArray[np.int64]:
    """Number of non-backtracking walks of ``steps`` steps between every pair
    of nodes, by direct counting."""
    n = len(nb)
    counts = np.zeros((n, n), np.int64)

    def go(first: int, node: int, previous: int, k: int) -> None:
        if k == steps:
            counts[first, node] += 1
            return
        for v in nb[node]:
            if v != previous:
                go(first, v, node, k + 1)

    for u in range(n):
        go(u, u, -1, 0)
    return counts


def test_walk_never_backtracks_and_first_step_is_uniform() -> None:
    g = _graph(_EDGES)
    a = g.to_scipy().toarray()
    run = simulate("PM-167", g, initial=[2], seed=7, max_steps=20_000)
    walk = run.series["position"]
    assert walk.size == 20_001 and walk[0] == 2 and run.stop_reason == "step-limit"
    assert np.all(a[walk[:-1], walk[1:]] == 1)          # moves along links
    assert np.all(walk[2:] != walk[:-2])                # never straight back
    assert run.node["visit_counts"].sum() == 20_001
    # every allowed turn is used, with equal frequency: P[(u,v) -> (v,w)] = 1/(deg(v) - 1)
    for v in range(g.n_nodes):
        for u in _neighbours(g)[v]:
            at = np.flatnonzero((walk[:-2] == u) & (walk[1:-1] == v))
            nxt = np.bincount(walk[at + 2], minlength=g.n_nodes)
            options = [w for w in _neighbours(g)[v] if w != u]
            assert nxt.sum() == nxt[options].sum() > 100
            if len(options) > 1:
                assert chisquare(nxt[options]).pvalue > 1e-4
    # first step: any neighbour of the start, Pr[X_0 = (w_0, u)] = 1/deg(w_0)
    first = ensemble("PM-167", g, n=30_000, seed=3, initial=[2], max_steps=1)
    counts = np.bincount(first.scalars["final_node"], minlength=g.n_nodes)
    assert counts[_neighbours(g)[2]].sum() == 30_000
    assert chisquare(counts[_neighbours(g)[2]]).pvalue > 1e-4


def test_end_point_distribution_matches_exact_enumeration() -> None:
    """Sampled walks and the 'distribution' variant against an exact
    enumeration of all non-backtracking walks on a graph that is not regular."""
    g = _graph(_EDGES)
    nb = _neighbours(g)
    steps = 9
    for start in (0, 5):
        exact = _exact(nb, start, steps)
        table = np.array([[float(row.get(v, Fraction(0))) for v in range(g.n_nodes)] for row in exact])
        assert np.allclose(table.sum(axis=1), 1.0)
        flow = simulate("PM-167", g, variant="distribution", initial=[start], max_steps=steps)
        assert np.allclose(flow.series["x"], table, rtol=0, atol=1e-14)
        for k in (2, 5, steps):
            runs = ensemble("PM-167", g, n=40_000, seed=11 + k, initial=[start], max_steps=k)
            counts = np.bincount(runs.scalars["final_node"], minlength=g.n_nodes)
            possible = table[k] > 0
            assert counts[~possible].sum() == 0
            assert chisquare(counts[possible], 40_000 * table[k][possible]).pvalue > 1e-4
    # a start spread over two nodes is the average of the two
    both = simulate("PM-167", g, variant="distribution", initial=[0, 5], max_steps=steps)
    mean = sum(np.array([[float(r.get(v, Fraction(0))) for v in range(g.n_nodes)] for r in _exact(nb, s, steps)])
               for s in (0, 5)) / 2
    assert np.allclose(both.series["x"], mean, rtol=0, atol=1e-14)


@pytest.mark.parametrize("name", ["petersen", "complete", "prism", "random"])
def test_distribution_variant_matches_walk_counts_of_eq_10(name: str) -> None:
    """Eq. (10): A^(1) = A, A^(2) = A^2 - dI, A^(k+1) = A A^(k) - (d-1) A^(k-1)
    counts the non-backtracking walks; Eq. (13): P~^(k) = A^(k) / (d (d-1)^(k-1))."""
    g = {"petersen": lambda: _graph(_PETERSEN), "complete": lambda: complete(5),
         "prism": lambda: _prism(5), "random": lambda: random_regular(12, 4, seed=3)}[name]()
    nb = _neighbours(g)
    d, _ = analytic.regular_graph_spectrum(g)
    rows = np.array([simulate("PM-167", g, variant="distribution", initial=[u], max_steps=7).series["x"]
                     for u in range(g.n_nodes)])      # rows[u, k, v]
    for k in range(1, 8):
        counted = _count_walks(nb, k)
        assert counted.sum() == g.n_nodes * d * (d - 1) ** (k - 1)
        assert np.array_equal(analytic.nonbacktracking_walk_counts(g, k), counted)
        assert np.allclose(analytic.nonbacktracking_transition_matrix(g, k), counted / (d * (d - 1) ** (k - 1)),
                           rtol=0, atol=1e-14)
        assert np.allclose(rows[:, k, :], counted / (d * (d - 1) ** (k - 1)), rtol=0, atol=1e-14)


def _q(k: int, x: NDArray[np.float64], d: int) -> NDArray[np.float64]:
    """Eq. (12): q_k(x) = sqrt((d-1)/d) U_k(x) - U_(k-2)(x) / sqrt(d(d-1)), with U_(-1) = 0."""
    lower = eval_chebyu(k - 2, x) if k >= 2 else np.zeros_like(x)
    return np.asarray(sqrt((d - 1) / d) * eval_chebyu(k, x) - lower / sqrt(d * (d - 1)), np.float64)


def test_chebyshev_form_of_eqs_11_and_12() -> None:
    """Eq. (11): A^(k) = sqrt(d (d-1)^(k-1)) q_k(A / (2 sqrt(d-1)))."""
    for g in (_graph(_PETERSEN), _prism(7), random_regular(14, 5, seed=1)):
        d, _ = analytic.regular_graph_spectrum(g)
        values, vectors = np.linalg.eigh(g.to_scipy().toarray())
        for k in range(1, 12):
            by_formula = (vectors * (sqrt(d * (d - 1) ** (k - 1)) * _q(k, values / (2 * sqrt(d - 1)), d))) @ vectors.T
            counts = analytic.nonbacktracking_walk_counts(g, k)
            assert np.allclose(by_formula, counts, rtol=1e-11, atol=1e-8)


@pytest.mark.parametrize("name", ["petersen", "prism", "complete", "random"])
def test_mixing_rate_of_theorem_1_1(name: str) -> None:
    """Theorem 1.1 (Eq. 6): the mixing rate is psi(lambda / (2 sqrt(d-1))) / sqrt(d-1).
    Claim 2.2 (Eq. 15): mu(k)/n <= max |P~^(k)_uv - 1/n| <= mu(k), with mu(k) the largest
    |q_k(lambda_i / (2 sqrt(d-1)))| / sqrt(d (d-1)^(k-1)) over the eigenvalues
    other than the first."""
    g = {"petersen": lambda: _graph(_PETERSEN), "prism": lambda: _prism(9), "complete": lambda: complete(6),
         "random": lambda: random_regular(16, 4, seed=5)}[name]()
    n = g.n_nodes
    d, lam = analytic.regular_graph_spectrum(g)
    assert lam < d
    rate = analytic.nonbacktracking_mixing_rate(d, lam)
    simple = analytic.simple_walk_mixing_rate(d, lam)
    # as far as double precision resolves the deviation from 1/n
    last = min(120, int(log(1e-9) / log(rate)))
    rows = np.array([simulate("PM-167", g, variant="distribution", initial=[u], max_steps=last).series["x"]
                     for u in range(n)])
    assert rows.shape == (n, last + 1, n)
    deviation = np.abs(rows - 1.0 / n).max(axis=(0, 2))
    values = np.sort(np.linalg.eigvalsh(g.to_scipy().toarray()))[:-1]
    for k in range(1, last + 1):
        mu = np.abs(_q(k, values / (2 * sqrt(d - 1)), d)).max() / sqrt(d * (d - 1) ** (k - 1))
        assert mu / n * (1 - 1e-6) <= deviation[k] <= mu * (1 + 1e-6), k
    if lam > 2 * sqrt(d - 1):
        # one eigenvalue dominates: the deviation shrinks by the rate at every step
        assert name == "prism"
        assert deviation[last] / deviation[last - 1] == pytest.approx(rate, rel=1e-4)
        assert rate == pytest.approx((lam + sqrt(lam * lam - 4 * (d - 1))) / (2 * (d - 1)))
        # Corollary 1.2, Eq. (7): d / (2(d-1)) <= rate / simple rate <= 1
        assert d / (2 * (d - 1)) <= rate / simple <= 1
    else:
        # the deviation oscillates under an envelope k (d-1)^(-k/2); between the bounds of
        # Claim 2.2 its k-th root is within a factor n^(-1/k) to (2k)^(1/k) of the rate
        assert rate == pytest.approx(1 / sqrt(d - 1))
        window = np.arange(last - 8, last + 1)
        root = (deviation[window] ** (1.0 / window)).max()
        assert rate * n ** (-1.0 / window[0]) * 0.97 <= root <= rate * (2 * last) ** (1.0 / window[0])
    if name == "complete":
        # Remark 2.6: on K_n the rates are 1/sqrt(n-2) and 1/(n-1)
        assert rate == pytest.approx(1 / sqrt(n - 2)) and simple == pytest.approx(1 / (n - 1))
    if name == "petersen":
        # lambda = 2 < 2 sqrt(2): the ratio of the rates is d / (2(d-1)) times 2 sqrt(d-1) / lambda
        assert lam == pytest.approx(2.0) and rate / simple == pytest.approx(3 / (2 * sqrt(2)))


def test_visits_are_spread_more_evenly_than_by_the_simple_walk() -> None:
    """Theorem 1.3 and Remark 3.4: over n steps on a regular
    expander the non-backtracking walk visits no node more than about
    log n / log log n times, the simple walk some node of the order of log n
    times.  Both are statements for large n; here only their order is checked,
    on one random 3-regular graph."""
    n = 4000
    g = random_regular(n, 3, seed=1)
    runs = ensemble("PM-167", g, n=200, seed=2, max_steps=n)
    most = runs.scalars["max_visits"]
    single = simulate("PM-167", g, seed=2, realisation=0, max_steps=n)
    assert single.node["visit_counts"].max() == most[0]
    simple = np.array([simulate("PM-027", g, seed=2, realisation=r, max_steps=n).node["visit_counts"].max()
                       for r in range(40)])
    gap = simple.mean() - most.mean()
    error = sqrt(simple.var(ddof=1) / simple.size + most.var(ddof=1) / most.size)
    assert gap > 10 * error and most.mean() < log(n) < simple.mean()
