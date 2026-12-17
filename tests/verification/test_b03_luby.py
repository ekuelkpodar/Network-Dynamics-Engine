"""Verification of PM-531, Luby's parallel maximal independent set
algorithms (SIAM J. Comput. 15(4), 1036-1053, 1986)."""

from __future__ import annotations

from math import log

import numpy as np

from unde import simulate
from unde.engines.e1_luby import _coins, prime_between
from unde.models.catalogue import SPECS
from unde.substrates import StaticGraph

M = next(s for s in SPECS if s.id == "PM-531")


def _graph(n: int, edges: list[tuple[int, int]]) -> StaticGraph:
    e = np.asarray(edges, np.int64).reshape(-1, 2)
    return StaticGraph.from_edges(n, e[:, 0], e[:, 1])


def _er(n: int, m: int, seed: int) -> tuple[StaticGraph, list[tuple[int, int]]]:
    rng = np.random.default_rng(seed)
    pairs = {(int(min(a, b)), int(max(a, b))) for a, b in rng.integers(0, n, (2 * m, 2)) if a != b}
    edges = sorted(pairs)
    rng.shuffle(edges)
    edges = edges[:m]
    return _graph(n, edges), edges


def test_output_is_a_maximal_independent_set() -> None:
    """Section 3.1: at the end I is independent and every vertex is in I
    or next to it, for all four algorithms and for graphs with isolated
    vertices, stars and cliques."""
    cases = [_er(200, 600, 1)[0], _graph(30, [(0, k) for k in range(1, 25)]),
             _graph(12, [(a, b) for a in range(12) for b in range(a + 1, 12)])]
    for g in cases:
        for variant in (None, "B", "C", "D"):
            for seed in range(3):
                r = simulate(M, g, {}, seed=seed, variant=variant)
                assert r.stop_reason == "absorbed"
                assert r.scalars["independent"] and r.scalars["maximal"]
    star = simulate(M, cases[1], {}, seed=0)
    assert star.node["in_set"][25:].all()  # isolated vertices always join


def test_phases_grow_like_log_n() -> None:
    """E(t_A) and E(t_B) are O(log n): from n = 100 to n = 10,000 (mean
    degree 8) the mean number of phases grows far slower than n."""
    for variant in (None, "B"):
        means = []
        for n in (100, 1000, 10_000):
            g = _er(n, 4 * n, n)[0]
            means.append(np.mean([simulate(M, g, {}, seed=s, variant=variant).scalars["phases"] for s in range(6)]))
        assert means[2] <= 3 * means[0]
        assert all(m <= 4 * log(n) for m, n in zip(means, (100, 1000, 10_000), strict=True))


def test_a_phase_removes_a_constant_fraction_of_edges() -> None:
    """Theorems 1 and 2: on average each phase deletes a constant fraction of
    the remaining edges, for mutually (A, B) and pairwise (C) independent
    choices.  The mean fraction in the first phase is at least 1/18 (the
    smallest constant legible in the read copy)."""
    g = _er(400, 1600, 7)[0]
    for variant in (None, "B", "C"):
        fr = []
        for s in range(40):
            ev = simulate(M, g, {}, seed=s, variant=variant).events
            first = int(np.argmax(ev["case"] != 1)) if variant == "C" else 0
            fr.append(1 - ev["edges_after"][first] / ev["edges_before"][first])
        assert np.mean(fr) >= 1 / 18


def test_lemma_a_neighbourhood_probability() -> None:
    """Lemma A: in Algorithm A, Pr[i in N(I')] >= (1/4)(1 - 1/(2n^2))
    min{sum(i), 1}, sum(i) = sum over neighbours j of 1/d(j)."""
    n = 60
    g, edges = _er(n, 150, 3)
    deg = np.bincount(np.asarray(edges).ravel(), minlength=n)
    s = np.zeros(n)
    for a, b in edges:
        s[a] += 1 / deg[b]
        s[b] += 1 / deg[a]
    reps = 3000
    hit = np.zeros(n)
    for k in range(reps):
        r = simulate(M, g, {}, seed=k)
        hit += (r.node["removed_phase"] == 1) & (r.node["in_set"] == 0)
    bound = 0.25 * (1 - 1 / (2 * n * n)) * np.minimum(s, 1)
    est = hit / reps
    assert np.all(est[deg > 0] >= bound[deg > 0] - 3 * np.sqrt(0.25 / reps))


def test_pairwise_independent_sample_space() -> None:
    """Section 4.2, Lemmas 1 and 2: over the q^2 points (x, y), coin i is 1
    when (x + y i) mod q < t_i, with chance t_i / q, and coins i != j are
    pairwise independent."""
    n = 23
    q = prime_between(n)
    assert q == 23 and prime_between(24) == 29
    thresh = np.asarray([1 + (3 * i) % 11 for i in range(n)], np.int64)
    alive = np.ones(n, np.bool_)
    table = np.asarray([_coins(q, x, y, alive, thresh) for x in range(q) for y in range(q)])
    assert np.allclose(table.mean(axis=0), thresh / q)
    both = table.T.astype(float) @ table.astype(float) / q ** 2
    expect = np.outer(thresh, thresh) / q ** 2
    off = ~np.eye(n, dtype=bool)
    assert np.allclose(both[off], expect[off])


def test_algorithm_d_is_deterministic_and_bounded() -> None:
    """Algorithm D is deterministic; every Case 2 phase deletes at least
    1/18 of the remaining edges (Theorem 3), Case 1 happens at most 16
    times, and the number of phases is at most log(n^2)/log(18/17) + 16."""
    for seed in range(3):
        n = 150
        g = _er(n, 500, 30 + seed)[0]
        runs = [simulate(M, g, {}, seed=s, variant="D") for s in range(2)]
        assert np.array_equal(runs[0].node["in_set"], runs[1].node["in_set"])
        sc = runs[0].scalars
        assert sc["min_fraction_removed"] >= 1 / 18
        assert sc["case1_phases"] <= 16
        assert sc["phases"] <= log(n * n) / log(18 / 17) + 16
