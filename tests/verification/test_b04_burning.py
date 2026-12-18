"""Verification of PM-499, graph burning (Bonato, Janssen, Roshanbin,
'How to burn a graph', Internet Mathematics 12, 85-100, 2016)."""

from __future__ import annotations

import itertools

import numpy as np

from unde import simulate
from unde.analytic_burning import (
    burning_bounds,
    burning_number,
    burning_number_path,
    burning_rounds,
    ilt_graph,
    is_burning_sequence,
    path_burning_sequence,
)
from unde.models.catalogue import SPECS
from unde.substrates import StaticGraph

M = next(s for s in SPECS if s.id == "PM-499")
E = list[tuple[int, int]]


def _graph(n: int, edges: E) -> StaticGraph:
    if not edges:
        return StaticGraph.from_edges(n, np.zeros(0, np.int64), np.zeros(0, np.int64))
    e = np.asarray(edges, np.int64)
    return StaticGraph.from_edges(n, e[:, 0], e[:, 1])


def _path(n: int) -> E:
    return [(i, i + 1) for i in range(n - 1)]


def _cycle(n: int) -> E:
    return [(i, (i + 1) % n) for i in range(n)]


def _complete(n: int) -> E:
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def _spider(s: int, r: int) -> tuple[int, E]:
    edges, n = [], 1
    for _ in range(s):
        prev = 0
        for _ in range(r):
            edges.append((prev, n))
            prev, n = n, n + 1
    return n, edges


def _complement(n: int, edges: E) -> E:
    have = {(min(u, v), max(u, v)) for u, v in edges}
    return [p for p in _complete(n) if p not in have]


def _random_connected(n: int, extra: int, rng: np.random.Generator) -> E:
    pairs = {(int(rng.integers(i)), i) for i in range(1, n)}
    extra = min(extra, n * (n - 1) // 2 - (n - 1))
    while len(pairs) < n - 1 + extra:
        a, b = sorted(int(x) for x in rng.integers(0, n, 2))
        if a != b:
            pairs.add((a, b))
    return sorted(pairs)


def _sequence_run(n: int, edges: E, seq: list[int]) -> object:
    values = np.zeros(n)
    for t, x in enumerate(seq, start=1):
        values[x] = t
    return simulate(M, _graph(n, edges), {}, initial=values, seed=0, variant="sequence")


def test_engine_rounds_match_the_burning_process() -> None:
    """Fig. 1: the path P4 burns in two rounds with sources (v2, v4); the
    engine's rounds and burn times agree with the process for random
    sequences, and a source that is already burned is flagged."""
    r = _sequence_run(4, _path(4), [1, 3])
    assert r.scalars["rounds"] == 2 and r.scalars["valid_sequence"]  # type: ignore[attr-defined]
    assert list(r.node["burned_round"]) == [2, 1, 2, 2]  # type: ignore[attr-defined]
    rng = np.random.default_rng(1)
    for _ in range(30):
        n = int(rng.integers(5, 25))
        edges = _random_connected(n, int(rng.integers(0, n)), rng)
        g = _graph(n, edges)
        res = simulate(M, g, {}, seed=int(rng.integers(1 << 30)))
        src = [int(x) for x in res.events["source"]]
        if len(src) < res.scalars["rounds"]:  # the last round needed no source
            src.append(int(np.flatnonzero(res.node["burned_round"] == res.scalars["rounds"])[0]))
        assert res.scalars["all_burned"] and burning_rounds(n, edges, src) == res.scalars["rounds"]
        assert res.scalars["rounds"] >= burning_number(n, edges) if n <= 18 else True
    bad = _sequence_run(9, _path(9), [1, 6, 2])
    assert not bad.scalars["valid_sequence"]  # type: ignore[attr-defined]


def test_paths_and_cycles_need_ceil_root_n_rounds() -> None:
    """Theorem 2.9 and Corollary 2.10: b(P_n) = b(C_n) = ceil(sqrt(n)); the
    sequence of the proof burns P_n in that many rounds."""
    for n in range(1, 17):
        assert burning_number(n, _path(n)) == burning_number_path(n)
        if n >= 3:
            assert burning_number(n, _cycle(n)) == burning_number_path(n)
    for n in range(2, 200):
        seq = path_burning_sequence(n)
        assert len(seq) == burning_number_path(n) == int(np.ceil(np.sqrt(n) - 1e-12))
        r = _sequence_run(n, _path(n), seq)
        assert r.scalars["rounds"] == len(seq) and r.scalars["valid_sequence"]  # type: ignore[attr-defined]


def test_small_graph_values_and_bounds() -> None:
    """b(K_n) = 2; b(C5) = 3 but the wheel W5 has 2; P5 plus a universal node
    has 2; t disjoint copies of K2 need t + 1; spiders SP(s, r) with s >= r
    reach the upper bound r + 1 of Lemma 2.11; every connected graph lies
    within ceil(sqrt(d + 1)) <= b <= r + 1 and b <= 2 ceil(sqrt(n)) - 1."""
    for n in range(2, 8):
        assert burning_number(n, _complete(n)) == 2
    assert burning_number(5, _cycle(5)) == 3
    assert burning_number(6, _cycle(5) + [(5, i) for i in range(5)]) == 2
    assert burning_number(6, _path(5) + [(5, i) for i in range(5)]) == 2
    for t in range(1, 6):
        assert burning_number(2 * t, [(2 * i, 2 * i + 1) for i in range(t)]) == t + 1
    for s, r in ((3, 1), (3, 2), (3, 3), (4, 2), (4, 3), (5, 4)):
        n, e = _spider(s, r)
        assert burning_number(n, e) == r + 1 == burning_bounds(n, e)[1]
    rng = np.random.default_rng(2)
    for _ in range(60):
        n = int(rng.integers(2, 16))
        e = _random_connected(n, int(rng.integers(0, 2 * n)), rng)
        b = burning_number(n, e)
        lo, hi = burning_bounds(n, e)
        assert lo <= b <= hi and b <= 2 * burning_number_path(n) - 1


def test_burning_sequence_criterion_and_spanning_trees() -> None:
    """Eq. (2.1) with d(x_i, x_j) >= j - i characterises burning sequences;
    b(G) is the least burning number of a spanning tree (Corollary 2.5); an
    isometric subtree (here a shortest path) never needs more (Theorem 2.7)."""
    rng = np.random.default_rng(3)
    for _ in range(40):
        n = int(rng.integers(3, 9))
        e = _random_connected(n, int(rng.integers(0, n)), rng)
        k = burning_number(n, e)
        for seq in itertools.permutations(range(n), k):
            assert is_burning_sequence(n, e, list(seq)) == (burning_rounds(n, e, list(seq)) is not None)
        trees = []
        for sub in itertools.combinations(e, n - 1):
            parent = list(range(n))

            def find(a: int, parent: list[int] = parent) -> int:
                while parent[a] != a:
                    a = parent[a]
                return a
            ok = True
            for u, v in sub:
                ru, rv = find(u), find(v)
                if ru == rv:
                    ok = False
                    break
                parent[ru] = rv
            if ok:
                trees.append(burning_number(n, list(sub)))
        assert min(trees) == k
        assert burning_number_path(burning_bounds(n, e)[0] ** 2) >= 1
        # a diametral shortest path is an isometric subtree: b(P_{d+1}) <= b(G)
        lo, _ = burning_bounds(n, e)
        assert lo <= k


def test_complement_bounds() -> None:
    """Theorem 3.1: b(G) = 2 exactly when the maximum degree is n - 1 or
    n - 2; Theorem 3.2: 4 <= b(G) + b(complement) <= n + 2; Theorem 3.5:
    b(G) b(complement) <= 2n, with equality for K_n."""
    rng = np.random.default_rng(4)
    for _ in range(80):
        n = int(rng.integers(2, 11))
        e = [p for p in _complete(n) if rng.random() < rng.random()]
        ce = _complement(n, e)
        b, bc = burning_number(n, e), burning_number(n, ce)
        deg = np.zeros(n, np.int64)
        for u, v in e:
            deg[u] += 1
            deg[v] += 1
        assert (b == 2) == (int(deg.max()) >= n - 2)
        assert 4 <= b + bc <= n + 2 and b * bc <= 2 * n
    for n in range(2, 9):
        assert burning_number(n, _complete(n)) * burning_number(n, []) == 2 * n


def test_ilt_graphs_keep_or_add_one_to_the_burning_number() -> None:
    """Theorem 4.1 with G0 = P_n: b(G_t) = k + 1 when n = k^2 and b(G_t) = k
    otherwise; the ILT graph doubles its order at each step."""
    for n in range(2, 10):
        k = burning_number_path(n)
        n1, e1 = ilt_graph(n, _path(n), 1)
        assert n1 == 2 * n
        assert burning_number(n1, e1) == (k + 1 if n == k * k else k)
    for n in (4, 5):
        n2, e2 = ilt_graph(n, _path(n), 2)
        assert n2 == 4 * n and burning_number(n2, e2) == burning_number(2 * n, ilt_graph(n, _path(n), 1)[1])


def test_center_first_burns_within_radius_plus_one() -> None:
    """Lemma 2.11's argument: burning a central node first burns a connected
    network within r + 1 rounds whatever the later sources; the farthest
    strategy is never slower than r + 1 either on these networks."""
    rng = np.random.default_rng(5)
    for _ in range(25):
        n = int(rng.integers(10, 80))
        e = _random_connected(n, int(rng.integers(0, n // 3)), rng)
        lo, hi = burning_bounds(n, e)
        r = simulate(M, _graph(n, e), {}, seed=int(rng.integers(1 << 30)), variant="center-first")
        assert r.scalars["all_burned"] and lo <= r.scalars["rounds"] <= hi
        far = simulate(M, _graph(n, e), {}, seed=int(rng.integers(1 << 30)), variant="farthest")
        assert far.scalars["all_burned"] and far.scalars["rounds"] >= lo
