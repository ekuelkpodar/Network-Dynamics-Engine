"""Verification of PM-389 node2vec walk (second-order-walk rule of engine E1)
and PM-390 elephant random walk (elephant-walk rule of engine E1).

Sources: Grover, Leskovec, 'node2vec: Scalable Feature Learning for
Networks', KDD 2016 (arXiv:1607.00653v1), Sec. 3.2; Schuetz, Trimper,
'Elephants can always remember', Phys. Rev. E 70, 045101(R) (2004)
(arXiv:cond-mat/0406593v2), rules D1 to D3 and Eq. (10) to (16).

The exact references in these tests are written from the sources' text and
share no code with the engines.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from unde import analytic, ensemble, simulate
from unde.substrates import path, ring
from unde.substrates.static import StaticGraph

# seven nodes with triangles, a square and a pendant-free tail: every distance 0, 1, 2 occurs
_EDGES = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 2), (5, 6), (6, 3), (1, 6)]


def _graph() -> StaticGraph:
    return StaticGraph.from_edges(7, [a for a, _ in _EDGES], [b for _, b in _EDGES])


def _nbrs() -> list[set[int]]:
    out: list[set[int]] = [set() for _ in range(7)]
    for a, b in _EDGES:
        out[a].add(b)
        out[b].add(a)
    return out


def _exact_paths(start: int, steps: int, p: Fraction, q: Fraction) -> dict[tuple[int, ...], Fraction]:
    """Probability of every walk of ``steps`` moves from ``start``, from Sec.
    3.2.2: pi_vx = alpha_pq(t, x) w_vx with alpha = 1/p, 1, 1/q for d_tx = 0,
    1, 2; the first move (no t) uniform over the neighbours."""
    nb = _nbrs()
    out: dict[tuple[int, ...], Fraction] = {}

    def go(walk: tuple[int, ...], weight: Fraction) -> None:
        if len(walk) == steps + 1:
            out[walk] = weight
            return
        v = walk[-1]
        options = sorted(nb[v])
        if len(walk) == 1:
            alphas = [Fraction(1)] * len(options)
        else:
            t = walk[-2]
            alphas = [1 / p if x == t else (Fraction(1) if x in nb[t] else 1 / q) for x in options]
        z = sum(alphas)
        for x, a in zip(options, alphas, strict=True):
            go((*walk, x), weight * a / z)

    go((start,), Fraction(1))
    return out


@pytest.mark.parametrize(("p", "q"), [(1.0, 0.5), (0.25, 4.0), (4.0, 0.25)])
def test_node2vec_three_step_paths_match_the_source_weights(p: float, q: float) -> None:
    """The joint law of (node after 2 steps, node after 3 steps), against the
    exact enumeration of all three-step walks (chi-square)."""
    g = _graph()
    exact = _exact_paths(1, 3, Fraction(p), Fraction(q))
    assert sum(exact.values()) == 1
    marg: dict[tuple[int, int], float] = {}
    for w, pr in exact.items():
        marg[(w[2], w[3])] = marg.get((w[2], w[3]), 0.0) + float(pr)
    n = 60_000
    e = ensemble("PM-389", g, n=n, seed=17, initial=[1], max_steps=3, params={"p": p, "q": q})
    assert set(e.scalars["length"].tolist()) == {3}
    counts: dict[tuple[int, int], int] = {}
    for a, b in zip(e.scalars["previous_node"].tolist(), e.scalars["final_node"].tolist(), strict=True):
        counts[(a, b)] = counts.get((a, b), 0) + 1
    r = simulate("PM-389", g, initial=[1], max_steps=3, seed=5, params={"p": p, "q": q})
    walk = r.events["walk"]
    assert walk.size == 4 and walk[0] == 1 and tuple(walk.tolist()) in exact
    assert set(counts) <= set(marg)
    chi2 = sum((counts.get(k, 0) - n * v) ** 2 / (n * v) for k, v in marg.items())
    dof = len(marg) - 1
    assert chi2 < dof + 5.0 * np.sqrt(2.0 * dof), (chi2, dof)


@pytest.mark.parametrize(("p", "q"), [(1.0, 0.5), (0.25, 4.0), (4.0, 0.25)])
def test_node2vec_long_run_visits_match_the_edge_chain(p: float, q: float) -> None:
    """Over a long walk the share of time on each node approaches the
    stationary law of the chain on arcs (t, v) built from Sec. 3.2.2, which
    the test solves itself by power iteration."""
    g = _graph()
    nb = _nbrs()
    arcs = [(t, v) for t in range(7) for v in sorted(nb[t])]
    idx = {a: i for i, a in enumerate(arcs)}
    m = np.zeros((len(arcs), len(arcs)))
    for (t, v), i in idx.items():
        opts = sorted(nb[v])
        al = np.array([1 / p if x == t else (1.0 if x in nb[t] else 1 / q) for x in opts])
        for x, a in zip(opts, al / al.sum(), strict=True):
            m[i, idx[(v, x)]] = a
    pi = np.full(len(arcs), 1.0 / len(arcs))
    for _ in range(5000):
        pi = pi @ m
    exact = np.zeros(7)
    for (_, v), i in idx.items():
        exact[v] += pi[i]
    assert np.allclose(analytic.node2vec_stationary(g, p, q), exact, atol=1e-9)
    r = simulate("PM-389", g, initial=[0], max_steps=400_000, seed=7, params={"p": p, "q": q})
    share = r.node["visits"] / r.node["visits"].sum()
    assert np.allclose(share, exact, atol=0.006), (share, exact)


def test_node2vec_p_q_one_is_the_simple_walk() -> None:
    """With p = q = 1 every alpha is 1 (Sec. 3.2.2): the walk is the simple
    random walk, whose long-run law is degree / 2E, and an ensemble's final
    node after two steps follows the two-step simple-walk matrix."""
    g = _graph()
    deg = np.array([len(s) for s in _nbrs()], float)
    assert np.allclose(analytic.node2vec_stationary(g, 1.0, 1.0), deg / deg.sum(), atol=1e-9)
    a = np.zeros((7, 7))
    for u, s in enumerate(_nbrs()):
        for v in s:
            a[u, v] = 1.0 / len(s)
    two = (a @ a)[4]
    e = ensemble("PM-389", g, n=60_000, seed=3, initial=[4], max_steps=2, params={"p": 1.0, "q": 1.0})
    freq = np.bincount(e.scalars["final_node"], minlength=7) / 60_000
    assert np.allclose(freq, two, atol=0.008)


def test_node2vec_small_p_returns_and_small_q_explores() -> None:
    """Sec. 3.2.2: a low p makes the walk backtrack, a low q sends it outward.
    On a ring of 200 nodes (no triangles: alpha is 1/p back, 1/q forward) the
    step back has probability (1/p)/(1/p + 1/q), so the distance covered
    in 200 steps is small for low p and large for low q."""
    g = ring(200)
    near = ensemble("PM-389", g, n=400, seed=1, initial=[0], max_steps=200, params={"p": 0.1, "q": 10.0})
    far = ensemble("PM-389", g, n=400, seed=1, initial=[0], max_steps=200, params={"p": 10.0, "q": 0.1})
    assert near.scalars["distinct_visited"].mean() < 6
    assert far.scalars["distinct_visited"].mean() > 100
    # one step back after the first move: exact probability (1/p)/(1/p+1/q)
    e = ensemble("PM-389", g, n=40_000, seed=2, initial=[0], max_steps=2, params={"p": 0.5, "q": 2.0})
    back = float(np.mean(e.scalars["final_node"] == 0))
    assert abs(back - 0.8) < 0.01


# ---------------------------------------------------------------- elephant walk
def _exact_elephant(t: int, p: Fraction, q: Fraction) -> dict[int, Fraction]:
    """Law of the displacement after t steps by following every history under
    rules D1 to D3: step 1 is +1 with probability q; step k + 1 copies a step
    drawn uniformly among steps 1..k with probability p and reverses it
    otherwise."""
    out: dict[int, Fraction] = {}

    def go(steps: tuple[int, ...], weight: Fraction) -> None:
        if len(steps) == t:
            x = sum(steps)
            out[x] = out.get(x, Fraction(0)) + weight
            return
        if not steps:
            go((1,), weight * q)
            go((-1,), weight * (1 - q))
            return
        k = len(steps)
        for s in steps:
            go((*steps, s), weight * p / k)
            go((*steps, -s), weight * (1 - p) / k)

    go((), Fraction(1))
    return out


@pytest.mark.parametrize(("p", "q"), [(0.2, 0.7), (0.75, 0.5), (0.95, 0.9)])
def test_elephant_distribution_matches_rules_d1_to_d3(p: float, q: float) -> None:
    t = 7
    exact = _exact_elephant(t, Fraction(p).limit_denominator(100), Fraction(q).limit_denominator(100))
    assert sum(exact.values()) == 1
    via18 = analytic.elephant_distribution(t, p, q)
    assert set(via18) == {x for x, v in exact.items() if v > 0}
    for x, v in exact.items():
        assert abs(via18.get(x, 0.0) - float(v)) < 1e-12
    n = 80_000
    e = ensemble("PM-390", ring(64), n=n, seed=11, initial=[10], max_steps=t, params={"p": p, "q": q})
    x = e.scalars["displacement"]
    chi2 = sum((np.count_nonzero(x == k) - n * float(v)) ** 2 / (n * float(v)) for k, v in exact.items())
    dof = len(exact) - 1
    assert chi2 < dof + 5.0 * np.sqrt(2.0 * dof), (chi2, dof)
    assert np.all((e.scalars["final_node"] - 10 - x) % 64 == 0)


@pytest.mark.parametrize(("p", "q"), [(0.1, 1.0), (0.6, 0.8), (0.9, 0.3)])
def test_elephant_mean_and_second_moment_match_eq_11_and_15(p: float, q: float) -> None:
    t = 60
    alpha, beta = 2 * p - 1, 2 * q - 1
    from math import exp, gamma, lgamma
    mean11 = beta * exp(lgamma(t + alpha) - lgamma(alpha + 1) - lgamma(t))
    assert abs(analytic.elephant_mean(t, p, q) - mean11) < 1e-9 * max(1.0, abs(mean11))
    m15 = t / (2 * alpha - 1) * (gamma(t + 2 * alpha) / (gamma(t + 1) * gamma(2 * alpha)) - 1)
    assert abs(analytic.elephant_second_moment(t, p) - m15) < 1e-9 * m15
    assert abs(analytic.elephant_second_moment_eq15(t, p) - m15) < 1e-9 * m15
    n = 60_000
    e = ensemble("PM-390", ring(500), n=n, seed=5, initial=[0], max_steps=t, params={"p": p, "q": q})
    x = e.scalars["displacement"].astype(float)
    assert abs(x.mean() - mean11) < 5 * x.std() / np.sqrt(n)
    x2 = x ** 2
    assert abs(x2.mean() - m15) < 5 * x2.std() / np.sqrt(n)


def test_elephant_second_moment_regimes_of_eq_16() -> None:
    """Eq. (16): <x_t^2> ~ t / (3 - 4p) below p = 3/4, ~ t ln t at 3/4 and
    ~ t^(4p-2) / ((4p - 3) Gamma(4p - 2)) above."""
    from math import gamma, log
    t = 10 ** 6
    assert abs(analytic.elephant_second_moment(t, 0.6) / (t / (3 - 4 * 0.6)) - 1) < 1e-3
    assert abs(analytic.elephant_second_moment(t, 0.75) / (t * log(t)) - 1) < 0.05
    p = 0.9
    ratio = analytic.elephant_second_moment(t, p) / (t ** (4 * p - 2) / ((4 * p - 3) * gamma(4 * p - 2)))
    assert abs(ratio - 1) < 1e-2
    # with q = 1/2 the mean is zero for every p (case iii)
    assert analytic.elephant_mean(50, 0.9, 0.5) == 0.0
    # p = 1/2 is the simple walk: <x_t^2> = t
    assert abs(analytic.elephant_second_moment(1000, 0.5) - 1000) < 1e-9


def test_elephant_runs_on_a_ring_and_stops_at_the_end_of_a_path() -> None:
    r = simulate("PM-390", ring(30), initial=[3], max_steps=100, seed=4, params={"p": 0.95, "q": 1.0})
    steps = r.events["steps"]
    assert steps.size == 100 and steps[0] == 1 and set(steps.tolist()) <= {-1, 1}
    assert r.scalars["displacement"] == int(steps.sum())
    assert r.scalars["final_node"] == (3 + int(steps.sum())) % 30
    # p = 1, q = 1: every step repeats the first (case ii), so a path of 10 nodes from node 2 is left
    # after 7 steps
    r = simulate("PM-390", path(10), initial=[2], max_steps=100, seed=1, params={"p": 1.0, "q": 1.0})
    assert r.stop_reason == "absorbed" and r.scalars["displacement"] == 7
    assert r.scalars["length"] == 7 and r.scalars["final_node"] == 9
    e = ensemble("PM-390", path(10), n=50, seed=1, initial=[2], max_steps=100, params={"p": 1.0, "q": 1.0})
    assert set(e.scalars["displacement"].tolist()) == {7}
    with pytest.raises(ValueError, match="line of nodes"):
        simulate("PM-390", _graph(), initial=[0], max_steps=5, seed=1)
