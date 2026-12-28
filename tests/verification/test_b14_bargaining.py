"""PM-404, bargaining in stationary networks.

Checked against M. Manea, 'Bargaining in stationary networks' (Amer. Econ.
Rev. 101 (2011) 2042-2080): the closed forms, threshold and limit payoffs
of Example 1, the fixed point of Eq. (2) and Lemma 2, convergence to the
limit of Theorems 2 and 4, Remark 4 (the limit does not depend on the
selection probabilities), Theorem 5 and Example 4 (equitable networks),
Corollary 2 (buyer-seller networks), Proposition 2, Proposition 3, Lemma 1
and Theorem 3.
"""

from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.csgraph import maximum_bipartite_matching

from unde import simulate
from unde.analytic_bargaining import (
    EXAMPLE1_G1,
    EXAMPLE1_G2,
    example1_g1_payoffs,
    example1_g2_payoffs,
    example1_g2_threshold,
    theorem3_bounds,
)
from unde.engines.e11_bargaining import limit_payoffs, links
from unde.models.catalogue import SPECS
from unde.substrates import StaticGraph, erdos_renyi, ring

MODEL = next(spec for spec in SPECS if spec.id == "PM-404")


def _graph(n: int, edges: tuple[tuple[int, int], ...] | list[tuple[int, int]],
           weights: list[float] | None = None) -> StaticGraph:
    return StaticGraph.from_edges(n, [a for a, _ in edges], [b for _, b in edges], weights)


def test_example_1_closed_forms() -> None:
    """The payoffs of g1 (p = 1/5) and of g2 (with g1's p = 1/5 kept on its four links),
    below and above delta-bar, match the closed forms of Example 1."""
    for d in (0.3, 0.6, 0.9, 0.95, 0.99):
        run = simulate(MODEL, _graph(5, EXAMPLE1_G1), {"delta": d}, seed=1)
        assert np.allclose(run.scalars["payoffs"], example1_g1_payoffs(d), atol=1e-9)
    for d in (0.3, 0.6, 0.9, 0.95, 0.97, 0.99, 0.999):
        run = simulate(MODEL, _graph(5, EXAMPLE1_G2), {"delta": d}, seed=1,
                       variant="fixed_link_probability")
        assert np.allclose(run.scalars["payoffs"], example1_g2_payoffs(d), atol=1e-8)


def test_example_1_g2_agreement_network_changes_at_the_threshold() -> None:
    """In g2 every link agrees below delta-bar = 10(9 - sqrt 2)/79 ~ 0.9602; above it the link
    (1, 5) does not, while g1's agreement network is g1 itself at every delta."""
    bar = example1_g2_threshold()
    assert abs(bar - 0.9602) < 1e-4
    below = simulate(MODEL, _graph(5, EXAMPLE1_G2), {"delta": bar - 0.002}, seed=1,
                     variant="fixed_link_probability").scalars
    above = simulate(MODEL, _graph(5, EXAMPLE1_G2), {"delta": bar + 0.002}, seed=1,
                     variant="fixed_link_probability").scalars
    assert below["disagreement"] == [] and above["disagreement"] == [[0, 4]]
    for d in (0.5, 0.99, 0.9999):
        assert simulate(MODEL, _graph(5, EXAMPLE1_G1), {"delta": d}, seed=1).scalars["disagreement"] == []


def test_example_1_limit_payoffs_and_algorithm_steps() -> None:
    """g1: limits 3/5, 3/5, 2/5, 2/5, 2/5 in one step (r = 2/3). g2: r1 = 1/2 with
    M1 = {3, 4}, L1 = {1} (x1 = 1/3), then r2 = 1 and players 2, 5 get 1/2."""
    i, j, _ = links(_graph(5, EXAMPLE1_G1))
    pay, steps = limit_payoffs(5, i, j)
    assert pay == [Fraction(3, 5)] * 2 + [Fraction(2, 5)] * 3
    assert [s["r"] for s in steps] == [Fraction(2, 3)]
    i, j, _ = links(_graph(5, EXAMPLE1_G2))
    pay, steps = limit_payoffs(5, i, j)
    assert pay == [Fraction(2, 3), Fraction(1, 2), Fraction(1, 3), Fraction(1, 3), Fraction(1, 2)]
    assert steps[0]["r"] == Fraction(1, 2) and steps[0]["M"] == [2, 3] and steps[0]["L"] == [0]
    assert steps[1]["r"] == 1 and sorted(steps[1]["rest"]) == [1, 4]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_payoffs_solve_the_fixed_point_and_converge_to_the_limit(seed: int) -> None:
    """Lemma 2's form of the fixed point holds at the end of the run, and the payoffs approach
    the algorithm's limit as delta -> 1 (Theorems 2 and 4), the gap falling roughly in
    proportion to 1 - delta."""
    graph = erdos_renyi(14, 3, seed=seed)
    gaps = []
    for d in (0.99, 0.999, 0.9999):
        s = simulate(MODEL, graph, {"delta": d, "tolerance": 1e-13}, seed=1).scalars
        assert s["lemma_2_residual"] < 1e-10
        gaps.append(s["gap_to_limit"])
    assert gaps[0] > 4 * gaps[1] > 16 * gaps[2] and gaps[2] < 1e-2


def test_limit_does_not_depend_on_selection_probabilities() -> None:
    """Remark 4: with random link probabilities (from weights) the payoffs at delta close to
    1 approach the same limit as with uniform ones, though the payoffs at moderate delta
    differ."""
    rng = np.random.default_rng(4)
    base = erdos_renyi(12, 3, seed=6)
    i, j, _ = links(base)
    weighted = _graph(12, list(zip(i.tolist(), j.tolist(), strict=True)),
                      rng.uniform(0.2, 5.0, size=i.size).tolist())
    uni = simulate(MODEL, weighted, {"delta": 0.9999}, seed=1).scalars
    wtd = simulate(MODEL, weighted, {"delta": 0.9999}, seed=1, variant="weighted_links").scalars
    assert uni["limit_payoffs"] == wtd["limit_payoffs"]
    assert max(uni["gap_to_limit"], wtd["gap_to_limit"]) < 1e-2
    a = simulate(MODEL, weighted, {"delta": 0.8}, seed=1).scalars["payoffs"]
    b = simulate(MODEL, weighted, {"delta": 0.8}, seed=1, variant="weighted_links").scalars["payoffs"]
    assert np.abs(np.subtract(a, b)).max() > 1e-3


def test_equitable_networks_of_theorem_5() -> None:
    """Theorem 5: odd cycles, even cycles and the complete network (Example 4, with
    p_ij = pi_i pi_j) have edge covers made of a matching and odd cycles and give everyone
    1/2 in the limit; a star does not (centre 3/4, leaves 1/4 with three leaves)."""
    for n in (5, 6, 7):
        s = simulate(MODEL, ring(n), {"delta": 0.9999}, seed=1).scalars
        assert s["equitable"] and s["gap_to_limit"] < 1e-3
    pi = np.array([0.4, 0.3, 0.15, 0.1, 0.05])
    edges = [(a, b) for a in range(5) for b in range(a + 1, 5)]
    complete = _graph(5, edges, [float(pi[a] * pi[b]) for a, b in edges])
    s = simulate(MODEL, complete, {"delta": 0.9999}, seed=1, variant="weighted_links").scalars
    assert s["equitable"] and np.allclose(s["payoffs"], 0.5, atol=1e-3)
    star = _graph(4, [(0, 1), (0, 2), (0, 3)])
    s = simulate(MODEL, star, {"delta": 0.9999}, seed=1).scalars
    assert s["limit_payoffs"] == [0.75, 0.25, 0.25, 0.25] and not s["equitable"]


def test_buyer_seller_networks_and_corollary_2() -> None:
    """Corollary 2: a buyer-seller network is equitable exactly when it has a perfect
    matching, over random bipartite networks of 5 + 5 players."""
    rng = np.random.default_rng(8)
    seen = {True: 0, False: 0}
    for _ in range(60):
        mask = rng.random((5, 5)) < 0.35
        rows, cols = np.nonzero(mask)
        if rows.size == 0:
            continue
        edges = [(int(a), int(b) + 5) for a, b in zip(rows, cols, strict=True)]
        g = _graph(10, edges)
        i, j, _ = links(g)
        pay, _ = limit_payoffs(10, i, j)
        match = maximum_bipartite_matching(sp.csr_array(mask.astype(np.int8)), perm_type="column")
        perfect = bool(np.all(match >= 0))
        assert all(x == Fraction(1, 2) for x in pay) is perfect
        seen[perfect] += 1
    assert seen[True] and seen[False]


@pytest.mark.parametrize("seed", [5, 9])
def test_proposition_2_and_theorem_3_bounds(seed: int) -> None:
    """In the limit v_i + v_j >= 1 on every link and = 1 on links of the agreement network
    (Proposition 2); every player keeps a link that agrees (Lemma 1); the ratios r_s increase
    strictly (Proposition 3); each step's M_s and L_s meet the bounds of Theorem 3."""
    graph = erdos_renyi(16, 3.5, seed=seed)
    s = simulate(MODEL, graph, {"delta": 0.9999}, seed=1).scalars
    lim = np.array(s["limit_payoffs"])
    i, j, _ = links(graph)
    assert np.all(lim[i] + lim[j] >= 1 - 1e-12)
    bad = {tuple(x) for x in s["disagreement"]}
    agree = [(a, b) for a, b in zip(i.tolist(), j.tolist(), strict=True) if (a, b) not in bad]
    assert all(abs(lim[a] + lim[b] - 1) < 1e-12 for a, b in agree)
    deg = np.bincount(np.concatenate([i, j]), minlength=16)
    touched = {a for a, _ in agree} | {b for _, b in agree}
    assert all(u in touched for u in range(16) if deg[u])
    rs = [st["r"] for st in s["limit_steps"]]
    assert all(x < y for x, y in itertools.pairwise(rs))
    for st in s["limit_steps"]:
        if st["M"]:
            lo, hi = theorem3_bounds(len(st["M"]), len(st["L"]))
            assert min(lim[st["M"]]) <= lo + 1e-12 and max(lim[st["L"]]) >= hi - 1e-12
