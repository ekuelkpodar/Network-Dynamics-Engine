"""PM-502, graph pebbling.

Checked against F. R. K. Chung, 'Pebbling in hypercubes' (SIAM J. Discrete
Math. 2 (1989) 467-472): the algorithm of Theorem 2 brings a pebble to the
target from every distribution of 2^n pebbles on the n-cube (Theorem 1)
moving only towards it, 2^n - 1 pebbles on the antipode do not suffice,
more than 2^(n+1) - q pebbles bring two (Theorem 2 (ii)), cost-p steps need
p^n (Theorem 3), and the pebbling numbers of Facts 4, 5, 7, 8 and 10 and
the answers to Questions 1 and 2 come out of an exact search.
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_pebbling import (
    clique_product_pebbling_number,
    complete_pebbling_number,
    cube_pebbling_number,
    cube_two_pebble_threshold,
    distributions,
    exact_pebbling_number,
    path_pebbling_number,
    path_product_pebbling_number,
    tree_pebbling_number,
)
from unde.engines.e8_pebbling import ChungPlanner, search
from unde.models.catalogue import SPECS
from unde.substrates import lattice

MODEL = next(spec for spec in SPECS if spec.id == "PM-502")


def _cube(n: int) -> list[list[int]]:
    return [[u ^ (1 << i) for i in range(n)] for u in range(1 << n)]


def _plan(counts: list[int], n: int, want: int) -> tuple[list[int], list[tuple[int, int]]]:
    planner = ChungPlanner(list(counts), n)
    planner.get(0, list(range(n)), want)
    return planner.c, planner.moves


def _toward(moves: list[tuple[int, int]]) -> bool:
    """Every step goes to a neighbour one closer to vertex 0 (one bit fewer)."""
    return all(bin(w).count("1") == bin(u).count("1") - 1 and bin(u ^ w).count("1") == 1
               for u, w in moves)


def _product(a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    nb = len(b)
    adj: list[list[int]] = [[] for _ in range(len(a) * nb)]
    for i in range(len(a)):
        for j in range(nb):
            adj[i * nb + j] += [k * nb + j for k in a[i]] + [i * nb + k for k in b[j]]
    return adj


def _k(t: int) -> list[list[int]]:
    return [[j for j in range(t) if j != i] for i in range(t)]


def _p(n: int) -> list[list[int]]:
    return [[j for j in (i - 1, i + 1) if 0 <= j < n] for i in range(n)]


def test_every_distribution_of_2_to_the_n_reaches_the_target() -> None:
    """Theorem 1 for n = 1..3, over every distribution of 2^n pebbles: the algorithm of
    Theorem 2 succeeds with legal steps, all towards the target (the remark after the
    proof)."""
    for n in (1, 2, 3):
        for counts in distributions(1 << n, cube_pebbling_number(n)):
            after, moves = _plan(counts, n, 1)
            assert after[0] >= 1 and _toward(moves) and min(after) >= 0


def test_random_distributions_on_larger_cubes() -> None:
    """Theorem 1 on the 4- to 8-cube through the engine, for random distributions avoiding
    the target and for random distributions on the vertices at least n/2 away."""
    rng = np.random.default_rng(3)
    for n in (4, 5, 6, 8):
        graph = lattice([2] * n, periodic=False)
        for seed in range(5):
            s = simulate(MODEL, graph, {}, seed=seed).scalars
            assert s["success"] and s["all_steps_toward_target"] and s["pebbles"] == 2 ** n
        far = [u for u in range(1 << n) if 2 * bin(u).count("1") >= n]
        for _ in range(200):
            counts = [0] * (1 << n)
            for u in rng.choice(far, size=1 << n):
                counts[u] += 1
            after, moves = _plan(counts, n, 1)
            assert after[0] >= 1 and _toward(moves)


def test_2_to_the_n_minus_1_on_the_antipode_fail() -> None:
    """2^n is needed (Fact 2, the diameter bound): exact search finds no way from 2^n - 1
    pebbles on the antipode, while the engine succeeds from 2^n there."""
    for n in (2, 3, 4):
        adj = _cube(n)
        counts = [0] * (1 << n)
        counts[-1] = 2 ** n - 1
        assert search(adj, counts, 0, 1, 2, False)[0] is None
        s = simulate(MODEL, lattice([2] * n, periodic=False), {}, seed=1,
                     variant="farthest").scalars
        assert s["success"] and s["steps"] == 2 ** n - 1


def test_two_pebbles_above_the_theorem_2_threshold() -> None:
    """Theorem 2 (ii): every distribution on the 2-cube, and random ones on the 3- to
    5-cube, with more than 2^(n+1) - q pebbles bring two pebbles to the target."""
    for m in range(1, 9):
        for counts in distributions(4, m):
            q = sum(x % 2 for x in counts)
            if m >= cube_two_pebble_threshold(2, q):
                after, moves = _plan(counts, 2, 2)
                assert after[0] >= 2 and _toward(moves)
    rng = np.random.default_rng(5)
    for n in (3, 4, 5):
        done = 0
        while done < 300:
            m = int(rng.integers(2 ** n, 2 ** (n + 1) + 1))
            counts = np.bincount(rng.integers(0, 1 << n, size=m), minlength=1 << n).tolist()
            q = sum(x % 2 for x in counts)
            if m < cube_two_pebble_threshold(n, q):
                continue
            after, moves = _plan(counts, n, 2)
            assert after[0] >= 2 and _toward(moves)
            done += 1


def test_theorem_3_with_costlier_steps() -> None:
    """Theorem 3 with every p_i = p: p^n pebbles anywhere reach vertex 0 with steps that
    remove p pebbles and move one towards it (exact search over every distribution for
    n = 2, p = 3 and 4; the antipode for n = 3, p = 3), and p^n - 1 on the antipode do not."""
    for p in (3, 4):
        assert exact_pebbling_number(_cube(2), 0, cost=p, toward_only=True,
                                     start=p * p - 1) == cube_pebbling_number(2, p)
    adj = _cube(3)
    for m, ok in ((27, True), (26, False)):
        counts = [0] * 8
        counts[7] = m
        assert (search(adj, counts, 0, 1, 3, True)[0] is not None) is ok
    s = simulate(MODEL, lattice([2, 2], periodic=False), {"cost": 3, "pebbles": 9}, seed=2,
                 variant="search_toward").scalars
    assert s["success"] and s["all_steps_toward_target"]


def test_pebbling_numbers_of_paths_cliques_and_products() -> None:
    """Facts 4, 5, 7 and 8 by exact search (f - 1 fails somewhere, f always works): paths
    P_4 and P_5 from an end, K_4 and K_5, K_2 x K_3 and K_3 x K_3, P_3 x P_3 at a corner."""
    for n in (4, 5):
        assert exact_pebbling_number(_p(n), 0, start=2 ** (n - 1) - 1) == path_pebbling_number(n - 1)
    for t in (4, 5):
        assert exact_pebbling_number(_k(t), 0, start=t - 1) == complete_pebbling_number(t)
    for sizes in ((2, 3), (3, 3)):
        f = clique_product_pebbling_number(sizes)
        assert exact_pebbling_number(_product(_k(sizes[0]), _k(sizes[1])), 0, start=f - 1) == f
    f = path_product_pebbling_number((2, 2))
    assert exact_pebbling_number(_product(_p(3), _p(3)), 0, start=f - 1) == f


def test_tree_pebbling_number_of_fact_10() -> None:
    """Fact 10, f(T, v) = sum 2^a_i - r + 1 over a maximum path partition, against exact
    search on small trees rooted at every vertex."""
    trees = [
        [[1, 2, 3], [0], [0], [0]],                          # star with three edges
        [[1], [0, 2, 3], [1], [1, 4], [3]],                  # spider
        [[1], [0, 2], [1, 3, 4], [2], [2, 5], [4]],          # caterpillar
    ]
    for adj in trees:
        for v in range(len(adj)):
            f = tree_pebbling_number(adj, v)
            assert exact_pebbling_number(adj, v, start=f - 1) == f


def test_question_answers_star_and_k3_times_p3() -> None:
    """Question 1: the star with three edges has pebbling number 5 (> max(2^diameter, |V|)
    = 4). Question 2: f(K_3 x P_3) = 9, not f(K_3) f(P_3) = 12. Pebbling numbers are maxima
    over the target vertex."""
    star = [[1, 2, 3], [0], [0], [0]]
    assert max(exact_pebbling_number(star, v, start=3) for v in range(4)) == 5
    g = _product(_k(3), _p(3))
    assert max(exact_pebbling_number(g, v, start=8) for v in range(9)) == 9
    assert complete_pebbling_number(3) * path_pebbling_number(2) == 12
