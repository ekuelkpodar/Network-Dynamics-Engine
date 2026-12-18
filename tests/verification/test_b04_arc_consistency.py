"""Verification of PM-430, Mackworth's network consistency algorithms
(Artificial Intelligence 8, 99-118, 1977)."""

from __future__ import annotations

import itertools

import numpy as np

from unde import simulate
from unde.analytic_consistency import (
    csp_ac1,
    csp_ac2,
    csp_ac3,
    csp_arc_consistent,
    csp_pc1,
    csp_pc2,
    csp_queens,
    csp_relations,
    csp_revise,
    csp_solutions,
)
from unde.models.catalogue import SPECS
from unde.substrates import StaticGraph

M = next(s for s in SPECS if s.id == "PM-430")
E = list[tuple[int, int]]


def _graph(n: int, edges: E) -> StaticGraph:
    e = np.asarray(edges, np.int64).reshape(-1, 2)
    return StaticGraph.from_edges(n, e[:, 0], e[:, 1])


def _random_edges(n: int, m: int, rng: np.random.Generator) -> E:
    pairs: set[tuple[int, int]] = set()
    while len(pairs) < min(m, n * (n - 1) // 2):
        a, b = sorted(int(x) for x in rng.integers(0, n, 2))
        if a != b:
            pairs.add((a, b))
    return sorted(pairs)


def _bits(b: int, k: int) -> np.ndarray:
    return np.array([(int(b) >> x) & 1 for x in range(k)], np.bool_)


def _pred(kind: str):  # type: ignore[no-untyped-def]
    if kind == "not-equal":
        return lambda i, j, x, y: x != y
    return lambda i, j, x, y: (x < y) if i < j else (y < x)


def test_fig1_inconsistencies_and_revise() -> None:
    """Section 3, Fig. 1: with P the strict order on {a, b, c}, D2 = {a, b, c}
    and D3 = {a, b}, the arc 2-3 (P(v3, v2)) is inconsistent and REVISE
    deletes a from D2; the path 3-5-4 is arc consistent but not path
    consistent: (a, b) is allowed by P(v3, v4) yet no x in D5 = {a, b} has
    P(a, x) and P(x, b), and path consistency deletes the pair."""
    lt = lambda i, j, x, y: x < y  # noqa: E731  P(v_i, v_j) on arc (i, j)
    rel = csp_relations(2, 3, [(1, 0)], lt)  # node 0 = v2, node 1 = v3, P(v3, v2)
    dom = [np.ones(3, np.bool_), np.array([1, 1, 0], np.bool_)]
    assert csp_revise(dom, rel, 0, 1) and list(dom[0]) == [False, True, True]
    assert not csp_revise(dom, rel, 0, 1)
    # path 3-5-4: nodes 0 = v3, 1 = v5, 2 = v4; P(v3, v4), P(v3, v5), P(v5, v4); domains {a, b}
    rel = csp_relations(3, 2, [(0, 2), (0, 1), (1, 2)], lt)
    dom = [np.ones(2, np.bool_) for _ in range(3)]
    ac, _ = csp_ac3(dom, rel)
    assert rel[(0, 2)][0, 1] and not (rel[(0, 1)][0] & rel[(1, 2)][:, 1]).any()
    y = csp_pc2(3, 2, dom, rel)
    assert not y[0][2][0, 1] and csp_solutions(3, dom, rel) == []
    assert not any(y[i][i].any() for i in range(3))  # Sec. 8: an unsolvable network empties
    del ac


def test_engine_ac1_and_ac3_reach_the_same_arc_consistent_domains() -> None:
    """AC-1 and AC-3 end at the same (largest) arc-consistent domains as the
    analytic algorithms; AC-3 needs no more REVISE calls than AC-1, and the
    domains only shrink."""
    rng = np.random.default_rng(1)
    for _ in range(40):
        n = int(rng.integers(5, 40))
        edges = _random_edges(n, int(rng.integers(n, 3 * n)), rng)
        kind = ["not-equal", "less-than"][int(rng.integers(2))]
        k = int(rng.integers(2, 6))
        params = {"K": k, "p": float(rng.uniform(0.4, 1.0))}
        seed = int(rng.integers(1 << 30))
        suffix = "" if kind == "not-equal" else "less-than"
        r3 = simulate(M, _graph(n, edges), params, seed=seed, variant=suffix or None)
        r1 = simulate(M, _graph(n, edges), params, seed=seed, variant=(suffix + "-ac1") if suffix else "ac1")
        assert list(r3.node["start_bits"]) == list(r1.node["start_bits"])
        assert list(r3.node["domain_bits"]) == list(r1.node["domain_bits"])
        assert r3.scalars["revise_calls"] <= r1.scalars["revise_calls"]
        start = [_bits(b, k) for b in r3.node["start_bits"]]
        rel = csp_relations(n, k, edges, _pred(kind))
        ref, _ = csp_ac1(start, rel)
        got = [_bits(b, k) for b in r3.node["domain_bits"]]
        assert all((a == b).all() for a, b in zip(ref, got, strict=True)) and csp_arc_consistent(got, rel)
        assert all((g <= s).all() for g, s in zip(got, start, strict=True))


def test_ac2_ac3_and_ac1_agree_and_keep_every_solution() -> None:
    """AC-2 (the Waltz filtering form) is a special ordering of AC-3: the
    three algorithms give the same domains, and no value used by a solution
    is ever deleted."""
    rng = np.random.default_rng(2)
    for _ in range(60):
        n = int(rng.integers(2, 8))
        k = int(rng.integers(2, 5))
        edges = _random_edges(n, int(rng.integers(1, n * (n - 1) // 2 + 1)), rng)
        rel = {}
        for i, j in edges:
            m = rng.random((k, k)) < 0.6
            rel[(i, j)], rel[(j, i)] = m, m.T.copy()
        dom = [rng.random(k) < 0.8 for _ in range(n)]
        a1, c1 = csp_ac1(dom, rel)
        a2, _ = csp_ac2(dom, rel, n)
        a3, c3 = csp_ac3(dom, rel)
        assert all((x == y).all() and (x == z).all() for x, y, z in zip(a1, a2, a3, strict=True))
        assert csp_arc_consistent(a3, rel) and c3 <= c1
        for sol in csp_solutions(n, dom, rel):
            assert all(a3[i][x] for i, x in enumerate(sol))


def test_five_queens_relations_of_figs_3_and_4() -> None:
    """Fig. 3(b): the relation R12 of the 5-queens network; Fig. 4: R25
    allows v2 = 3, v5 = 1 but the induced relation R21 . R15 does not, so
    path consistency forbids the pair; the network has 10 solutions and
    PC-2 keeps all of them."""
    dom, rel = csp_queens(5)
    expect = np.array([[0, 0, 1, 1, 1], [0, 0, 0, 1, 1], [1, 0, 0, 0, 1], [1, 1, 0, 0, 0], [1, 1, 1, 0, 0]], bool)
    assert (rel[(0, 1)] == expect).all()
    induced = (rel[(1, 0)].astype(int) @ rel[(0, 4)].astype(int)) > 0
    assert rel[(1, 4)][2, 0] and not induced[2, 0]
    y = csp_pc2(5, 5, dom, rel)
    assert not y[1][4][2, 0]
    sols = csp_solutions(5, dom, rel)
    assert len(sols) == 10
    for s in sols:
        assert all(y[i][j][s[i], s[j]] for i in range(5) for j in range(5))


def test_path_consistency_pc1_pc2_and_the_theorem() -> None:
    """PC-1 and PC-2 give the same network; it is path consistent on all
    paths of length 2 and, by Montanari's theorem, of length 3; it is
    equivalent (same solutions) and contains the minimal network."""
    rng = np.random.default_rng(3)
    for _ in range(25):
        n = int(rng.integers(3, 6))
        k = int(rng.integers(2, 4))
        rel = {}
        for i, j in itertools.combinations(range(n), 2):
            m = rng.random((k, k)) < 0.7
            rel[(i, j)], rel[(j, i)] = m, m.T.copy()
        dom = [rng.random(k) < 0.9 for _ in range(n)]
        y1, y2 = csp_pc1(n, k, dom, rel), csp_pc2(n, k, dom, rel)
        assert all((y1[i][j] == y2[i][j]).all() for i in range(n) for j in range(n))
        y = y2
        b = [[m.astype(int) for m in row] for row in y]
        for i, j, kk in itertools.product(range(n), repeat=3):
            assert not (y[i][j] & ~((b[i][kk] @ b[kk][kk] @ b[kk][j]) > 0)).any()
        for i, j, a, c in itertools.product(range(n), repeat=4):
            assert not (y[i][j] & ~((b[i][a] @ b[a][a] @ b[a][c] @ b[c][c] @ b[c][j]) > 0)).any()
        sols = csp_solutions(n, dom, rel)
        new_dom = [np.diag(y[i][i]).copy() for i in range(n)]
        new_rel = {(i, j): y[i][j] for i in range(n) for j in range(n) if i != j}
        assert csp_solutions(n, new_dom, new_rel) == sols
        for s in sols:
            assert all(y[i][j][s[i], s[j]] for i in range(n) for j in range(n))


def test_three_colouring_needs_more_than_arc_consistency() -> None:
    """Section 7.4: deciding 3-colourability is the hard 'central problem'.
    With three colours K4 has no colouring, yet neither arc nor path
    consistency deletes anything (the minimal network, from the solutions,
    is empty), so these local methods cannot settle the problem; a
    precoloured node propagates through the engine on a path."""
    rel = csp_relations(4, 3, list(itertools.combinations(range(4), 2)), lambda i, j, x, y: x != y)
    dom = [np.ones(3, np.bool_) for _ in range(4)]
    ac, _ = csp_ac3(dom, rel)
    assert all(d.all() for d in ac) and csp_solutions(4, dom, rel) == []
    y = csp_pc2(4, 3, dom, rel)
    assert all(y[i][i].sum() == 3 for i in range(4))
    r = simulate(M, _graph(4, list(itertools.combinations(range(4), 2))), {"K": 3, "p": 1.0}, seed=0)
    assert r.scalars["values_deleted"] == 0
    # two colours on a path with one end fixed: the colouring is forced along the path
    n = 9
    init = -np.ones(n)
    init[0] = 1
    r = simulate(M, _graph(n, [(i, i + 1) for i in range(n - 1)]), {"K": 2, "p": 1.0}, initial=init, seed=0)
    assert r.scalars["fixed_variables"] == n and list(r.node["smallest_value"]) == [(1 + i) % 2 for i in range(n)]
    # an odd cycle with two colours and a fixed node: a domain empties
    r = simulate(M, _graph(5, [(i, (i + 1) % 5) for i in range(5)]), {"K": 2, "p": 1.0},
                 initial=np.array([0.0, -1, -1, -1, -1]), seed=0)
    assert r.scalars["empty_domains"] >= 1
