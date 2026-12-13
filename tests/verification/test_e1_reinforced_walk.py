"""Verification of PM-322 Reinforced random walk (reinforced-walk rule of engine E1).

Source: Pemantle, 'A survey of random processes with reinforcement',
Probability Surveys 4, 1-79 (2007), read as arXiv:math/0610076v2.  Sec. 5:
every edge starts with weight 1; the walker moves to a neighbour with
probability proportional to the weight of the edge; the weight of the edge
just crossed grows by 1 (Sec. 5.1: by a constant c).  On a tree the departures
from a vertex are a Pólya urn with one ball per edge (1 + c on the edge towards
the start, at a vertex other than the start) and reinforcement 2c (Sec. 5.1).
Theorem 5.1: the walk is a mixture of Markov chains, so the probability of a
path depends only on its transition counts.  Sec. 5.2: the once-reinforced
walk, whose edges have weight 1 before and 1 + delta after their first
crossing.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import pairwise, product

import numpy as np
import pytest
from scipy import stats

from unde import analytic, ensemble, simulate
from unde.engines.e1_reinforced import reinforced_steps
from unde.engines.rng import seed_state, uniform
from unde.engines.structural import reverse_edge_index
from unde.substrates import erdos_renyi, path, star
from unde.substrates.static import StaticGraph

# five nodes: a triangle 0-1-2, a tail 2-3-4 and the chord 1-3
_EDGES = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (1, 3)]
#: significance level of the statistical comparisons (seeds are fixed, so a
#: test either passes or fails every time)
_ALPHA = 1e-3


def _small() -> StaticGraph:
    return StaticGraph.from_edges(5, [a for a, _ in _EDGES], [b for _, b in _EDGES])


def _neighbours(g: StaticGraph) -> list[list[int]]:
    return [sorted(int(v) for v in g.indices[g.indptr[u]:g.indptr[u + 1]]) for u in range(g.n_nodes)]


def _enumerate(nb: list[list[int]], start: int, steps: int, c: Fraction, once: bool) -> dict[tuple[int, ...], Fraction]:
    """Every path of ``steps`` steps from ``start`` with its exact probability,
    by the definition of the source: weights 1, choice proportional to weight,
    then the crossed edge gains c (``once``: only at its first crossing).
    Plain Python with exact fractions; shares nothing with the engine."""
    out: dict[tuple[int, ...], Fraction] = {}

    def go(route: tuple[int, ...], weight: dict[frozenset[int], Fraction], prob: Fraction) -> None:
        if len(route) == steps + 1:
            out[route] = prob
            return
        u = route[-1]
        total = sum((weight.get(frozenset((u, z)), Fraction(1)) for z in nb[u]), Fraction(0))
        for v in nb[u]:
            key = frozenset((u, v))
            w = weight.get(key, Fraction(1))
            after = dict(weight)
            if not once or key not in weight:
                after[key] = w + c
            go((*route, v), after, prob * w / total)

    go((start,), {}, Fraction(1))
    return out


def _chi_square_p(observed: Counter[object], expected: dict[object, float], n: int) -> float:
    """p-value of Pearson's test of the observed counts against the expected
    probabilities; outcomes expected fewer than 5 times are pooled."""
    obs, exp = [], []
    pooled_obs, pooled_exp = 0.0, 0.0
    for key, p in expected.items():
        if p * n < 5:
            pooled_obs += observed.get(key, 0)
            pooled_exp += p * n
        else:
            obs.append(float(observed.get(key, 0)))
            exp.append(p * n)
    assert set(observed) <= set(expected), "an outcome occurred that has probability 0"
    if pooled_exp > 0:
        obs.append(pooled_obs)
        exp.append(pooled_exp)
    assert len(obs) > 1
    return float(stats.chisquare(obs, np.asarray(exp) * (sum(obs) / sum(exp))).pvalue)


@pytest.mark.parametrize("scheme", ["every", "once"])
def test_ensemble_matches_exact_path_enumeration(scheme: str) -> None:
    """Joint distribution of the end node, the number of nodes visited and the
    number of returns to the start after 7 steps, against the enumeration of
    all paths with exact probabilities."""
    g, steps, c, n = _small(), 7, Fraction(3, 2), 60_000
    paths = _enumerate(_neighbours(g), 0, steps, c, scheme == "once")
    assert sum(paths.values()) == 1
    exact: dict[object, float] = defaultdict(float)
    for route, p in paths.items():
        exact[route[-1], len(set(route)), route[1:].count(0)] += float(p)
    out = ensemble("PM-322", g, {"increment": float(c)}, n=n, initial=[0], seed=11, max_steps=steps,
                   variant=None if scheme == "every" else "once")
    s = out.scalars
    seen = Counter(zip((int(x) for x in s["final_node"]), (int(x) for x in s["visited_nodes"]),
                       (int(x) for x in s["returns_to_start"]), strict=True))
    assert _chi_square_p(seen, dict(exact), n) > _ALPHA
    # the two schemes differ: the same test against the other scheme's probabilities fails
    other = _enumerate(_neighbours(g), 0, steps, c, scheme != "once")
    wrong: dict[object, float] = defaultdict(float)
    for route, p in other.items():
        wrong[route[-1], len(set(route)), route[1:].count(0)] += float(p)
    assert _chi_square_p(seen, dict(wrong), n) < 1e-12


def _dirichlet_multinomial(counts: tuple[int, ...], alpha: float) -> float:
    """Probability of the counts of the colours among sum(counts) draws from a
    Pólya urn whose limit is Dirichlet(alpha, ..., alpha)."""
    m, k = sum(counts), len(counts)
    log_p = math.lgamma(m + 1) + math.lgamma(k * alpha) - math.lgamma(m + k * alpha)
    for x in counts:
        log_p += math.lgamma(x + alpha) - math.lgamma(alpha) - math.lgamma(x + 1)
    return math.exp(log_p)


@pytest.mark.parametrize("c", [1.0, 0.5, 3.0])
def test_star_visits_follow_the_polya_urn_of_the_source(c: float) -> None:
    """Star with three leaves, start at the centre: the leaves visited in the
    first m excursions are m draws from a Pólya urn with one ball per leaf and
    reinforcement 2c (Sec. 5.1), i.e. Dirichlet-multinomial with parameters
    1/(2c).  Checked on the largest number of crossings of one link, which is
    twice the largest count."""
    m, n = 24, 40_000
    out = ensemble("PM-322", star(4), {"increment": c}, n=n, initial=[0], seed=5, max_steps=2 * m)
    assert np.all(out.scalars["returns_to_start"] == m) and np.all(out.scalars["final_node"] == 0)
    exact: dict[object, float] = defaultdict(float)
    for a, b in product(range(m + 1), repeat=2):
        if a + b <= m:
            exact[2 * max(a, b, m - a - b)] += _dirichlet_multinomial((a, b, m - a - b), 1 / (2 * c))
    assert abs(sum(exact.values()) - 1) < 1e-9
    seen = Counter(int(x) for x in out.scalars["most_crossings_of_a_link"])
    assert _chi_square_p(seen, dict(exact), n) > _ALPHA
    # and the library's parameters are those of the source
    assert np.allclose(analytic.reinforced_walk_tree_urn(3, c, start=True), 1 / (2 * c))


def test_urn_of_a_vertex_other_than_the_start_has_the_parent_ball() -> None:
    """Path 0 - 1 - 2 started on node 0.  After the first step the walker is on
    node 1, whose urn holds 1 + c balls for the edge back to the start and 1
    for the other, and gains 2c per excursion (Sec. 5.1: initial composition
    (1 + c, 1), reinforcement 2c).  The number of the first m excursions that
    return to the start is beta-binomial with parameters (1 + c)/(2c), 1/(2c)."""
    c, m, n = 2.0, 30, 40_000
    out = ensemble("PM-322", path(3), {"increment": c}, n=n, initial=[0], seed=8, max_steps=2 * m + 1)
    back = Counter(int(x) for x in out.scalars["returns_to_start"])
    alpha = analytic.reinforced_walk_tree_urn(2, c)
    assert np.allclose(alpha, [(1 + c) / (2 * c), 1 / (2 * c)])
    pmf = analytic.polya_urn_draws_pmf(m, float(alpha[0]), float(alpha[1]))
    # the closed form against the urn itself, drawn step by step with exact fractions
    urn = {0: Fraction(1)}
    for i in range(m):
        nxt: dict[int, Fraction] = defaultdict(Fraction)
        for k, p in urn.items():
            first, second = 1 + Fraction(c) + 2 * Fraction(c) * k, 1 + 2 * Fraction(c) * (i - k)
            nxt[k + 1] += p * first / (first + second)
            nxt[k] += p * second / (first + second)
        urn = dict(nxt)
    assert np.allclose(pmf, [float(urn[k]) for k in range(m + 1)], rtol=1e-10)
    assert _chi_square_p(back, {k: float(pmf[k]) for k in range(m + 1)}, n) > _ALPHA
    # without the ball of the parent edge the fit fails
    plain = analytic.polya_urn_draws_pmf(m, 1 / (2 * c), 1 / (2 * c))
    assert _chi_square_p(back, {k: float(plain[k]) for k in range(m + 1)}, n) < 1e-12


def test_path_probability_depends_only_on_the_transition_counts() -> None:
    """Theorem 5.1: the walk is a mixture of Markov chains.  Then two paths
    from the same start with the same number of transitions between every
    ordered pair of nodes are equally likely.  Checked on all paths of 8 steps
    with exact fractions, and for the library's path probability."""
    g, c = _small(), Fraction(5, 2)
    paths = _enumerate(_neighbours(g), 0, 8, c, False)
    groups: dict[frozenset[tuple[tuple[int, int], int]], set[Fraction]] = defaultdict(set)
    sizes: Counter[frozenset[tuple[tuple[int, int], int]]] = Counter()
    for route, p in paths.items():
        key = frozenset(Counter(pairwise(route)).items())
        groups[key].add(p)
        sizes[key] += 1
    assert max(sizes.values()) > 1 and all(len(values) == 1 for values in groups.values())
    for route in list(paths)[::37]:
        assert analytic.reinforced_walk_path_probability(g, route, float(c)) == pytest.approx(
            float(paths[route]), rel=1e-12)
    # the once-reinforced walk does not have this property
    once = _enumerate(_neighbours(g), 0, 8, c, True)
    mixed: dict[frozenset[tuple[tuple[int, int], int]], set[Fraction]] = defaultdict(set)
    for route, p in once.items():
        mixed[frozenset(Counter(pairwise(route)).items())].add(p)
    assert any(len(values) > 1 for values in mixed.values())
    for route in list(once)[::37]:
        assert analytic.reinforced_walk_path_probability(g, route, float(c), once=True) == pytest.approx(
            float(once[route]), rel=1e-12)


@pytest.mark.parametrize("once", [False, True])
def test_weights_follow_the_definition_step_by_step(once: bool) -> None:
    """The compiled kernel against the definition: at every step the weights
    are 1 plus c per earlier crossing (once: 1 + c after the first), and the
    node chosen is the one the uniform number of that step selects from the
    cumulated weights."""
    g = erdos_renyi(30, 4.0, seed=2)
    keep = np.flatnonzero(g.out_degree > 0)
    assert keep.size == g.n_nodes, "the test graph must have no isolated node"
    indptr, indices = np.asarray(g.indptr, np.int64), np.asarray(g.indices, np.int64)
    rev = reverse_edge_index(indptr, indices)
    c = 0.75
    weight = np.ones(indices.size)
    crossings = np.zeros(indices.size, np.int64)
    visits = np.zeros(g.n_nodes, np.int64)
    rng, shadow = seed_state(np.uint64(99)), seed_state(np.uint64(99))
    count: Counter[frozenset[int]] = Counter()
    u = 3
    for _ in range(400):
        near = [int(v) for v in indices[indptr[u]:indptr[u + 1]]]
        mine = [1.0 + (c * (count[frozenset((u, v))] > 0) if once else c * count[frozenset((u, v))]) for v in near]
        assert np.allclose(weight[indptr[u]:indptr[u + 1]], mine)
        x = uniform(shadow) * sum(mine)
        expected = near[int(np.searchsorted(np.cumsum(mine), x, side="right"))]
        v = int(reinforced_steps(u, 1, indptr, indices, rev, weight, crossings, visits, c, once, rng))
        assert v == expected
        count[frozenset((u, v))] += 1
        u = v
    assert int(crossings.sum()) == 400 == int(visits.sum())

    # and through the library: the recorded positions reproduce the link list of the run
    run = simulate("PM-322", g, {"increment": c}, initial=[3], seed=4, max_steps=300,
                   variant="once" if once else None)
    walk = [int(x) for x in run.series["position"]]
    used = Counter(frozenset(step) for step in pairwise(walk))
    for a, b, k, w in zip(run.events["node_a"], run.events["node_b"], run.events["crossings"],
                          run.events["weight"], strict=True):
        assert k == used[frozenset((int(a), int(b)))]
        assert w == pytest.approx(1.0 + (c * (k > 0) if once else c * k))
    assert np.array_equal(run.node["visits"], np.bincount(walk, minlength=g.n_nodes))
    assert run.scalars["links_crossed"] == len(used) and run.scalars["visited_nodes"] == len(set(walk))


def test_zero_increment_is_the_simple_random_walk() -> None:
    """With c = 0 the weights stay 1: the end node after k steps has the
    distribution of the ordinary random walk, row 0 of (D^-1 A)^k."""
    g, k, n = _small(), 6, 40_000
    adj = np.asarray(g.to_scipy().todense(), float)
    exact = np.linalg.matrix_power(adj / adj.sum(axis=1, keepdims=True), k)[0]
    out = ensemble("PM-322", g, {"increment": 0.0}, n=n, initial=[0], seed=3, max_steps=k)
    seen = Counter(int(x) for x in out.scalars["final_node"])
    assert _chi_square_p(seen, {v: float(exact[v]) for v in range(5) if exact[v] > 0}, n) > _ALPHA
    # with reinforcement the same comparison fails
    out = ensemble("PM-322", g, {"increment": 4.0}, n=n, initial=[0], seed=3, max_steps=k)
    seen = Counter(int(x) for x in out.scalars["final_node"])
    assert _chi_square_p(seen, {v: float(exact[v]) for v in range(5) if exact[v] > 0}, n) < 1e-12


def test_single_run_equals_ensemble_member() -> None:
    g = erdos_renyi(40, 5.0, seed=1)
    if int(g.out_degree.min()) < 1:
        pytest.skip("the generated graph has an isolated node")
    many = ensemble("PM-322", g, n=6, seed=21, max_steps=500)
    for k in range(6):
        one = simulate("PM-322", g, seed=21, realisation=k, max_steps=500)
        for name in ("start_node", "final_node", "visited_nodes", "returns_to_start", "links_crossed",
                     "most_crossings_of_a_link"):
            assert one.scalars[name] == many.scalars[name][k], name
        assert one.stop_reason == "step-limit" and one.t.size == 501
