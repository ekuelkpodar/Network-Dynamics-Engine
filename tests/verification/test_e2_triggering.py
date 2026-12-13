"""PM-018, the triggering model of Kempe, Kleinberg and Tardos (Sec. 4).

The engine draws every node's triggering set and spreads the activation over
the live links.  The checks are independent of it: probabilities worked out
by hand, the exact distribution of the final active set by enumerating all
triggering sets, the source's statements that the model contains the Linear
Threshold Model (Claim 2.6), the Independent Cascade Model and the
Only-Listen-Once Model, and Theorems 4.2 and 2.1 (the influence is
submodular, so greedy selection is within 1 - 1/e of the best set).

Tolerances of the simulated checks: a frequency or a mean must lie within 4
standard errors of its exact value, and a distribution over final sets must
pass a chi-square test at the 0.001 level; the seeds are fixed.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pytest
from test_e2_general_threshold import (
    DST,
    LEVEL,
    SRC,
    VAL,
    assert_same_distribution,
    final_sets,
    frequency_ok,
    network,
)

import unde
from unde import analytic

MODEL = "PM-018"
DISTRIBUTIONS = ("independent", "at-most-one", "all-or-none")
#: the threshold function with the same process as each distribution of the triggering set
THRESHOLD_FORM = {"independent": "independent", "at-most-one": "linear", "all-or-none": "any-neighbour"}


def params(distribution: str) -> dict[str, Any]:
    return {"triggering_sets": distribution, "weights": "edge-weights", "level": LEVEL}


def test_one_node_with_two_active_neighbours_follows_each_distribution() -> None:
    """Node 2 has the in-neighbours 0 (link value 0.3) and 1 (0.4), both
    active.  It becomes active if its triggering set is not empty: by hand,
    1 - 0.7 * 0.6 (independent), 0.3 + 0.4 (at most one), the level 0.25
    (all or none).  With node 0 alone active: 0.3, 0.3 and 0.25."""
    g = unde.StaticGraph.from_edges(3, [0, 1], [2, 2], [0.3, 0.4], directed=True)
    runs = 20_000
    by_hand = {"independent": (0.58, 0.3), "at-most-one": (0.7, 0.3), "all-or-none": (0.25, 0.25)}
    for distribution, (both, one) in by_hand.items():
        p = {"triggering_sets": distribution, "weights": "edge-weights", "level": 0.25}
        for start, prob in (([0, 1], both), ([0], one)):
            seen = final_sets(MODEL, g, p, start, runs)
            hits = sum(k for s, k in seen.items() if 2 in s)
            assert frequency_ok(hits, runs, prob), (distribution, start, hits / runs, prob)


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_final_sets_match_the_enumeration_of_triggering_sets(distribution: str) -> None:
    """The whole distribution of the final active set on the six-node network
    (with a cycle) equals the one obtained by listing every combination of
    triggering sets and following the live links."""
    runs = 40_000
    for start in ([0], [0, 3]):
        exact = analytic.triggering_distribution(6, SRC, DST, VAL, distribution, start, level=LEVEL)
        seen = final_sets(MODEL, network(), params(distribution), start, runs)
        assert_same_distribution(seen, exact, runs)
        mean = sum(len(s) * k for s, k in seen.items()) / runs
        var = sum(len(s) ** 2 * p for s, p in exact.items()) - analytic.expected_spread(exact) ** 2
        assert abs(mean - analytic.expected_spread(exact)) <= 4.0 * math.sqrt(var / runs) + 1e-12


def _same(a: dict[frozenset[int], float], b: dict[frozenset[int], float]) -> bool:
    return all(math.isclose(a.get(k, 0.0), b.get(k, 0.0), abs_tol=1e-12) for k in set(a) | set(b))


def test_at_most_one_is_the_linear_threshold_process_of_claim_2_6() -> None:
    """Claim 2.6: the active sets of the Linear Threshold process and the
    sets reachable over live edges, when every node picks at most one
    in-edge (w with probability b_{v,w}), have the same distribution.
    Exactly, on networks with cycles; and the engine against the
    catalogue's Linear Threshold model (PM-019)."""
    for start in ([0], [3], [0, 3], [1, 4]):
        live = analytic.triggering_distribution(6, SRC, DST, VAL, "at-most-one", start)
        threshold = analytic.general_threshold_distribution(6, SRC, DST, VAL, "linear", start)
        assert _same(live, threshold)
    rng = np.random.default_rng(5)
    for _ in range(4):  # random networks of five nodes, every possible link with probability 0.6
        pairs = [(u, v) for u in range(5) for v in range(5) if u != v and rng.random() < 0.6]
        src, dst = [u for u, _ in pairs], [v for _, v in pairs]
        raw = rng.random(len(pairs))
        into = np.bincount(dst, weights=raw, minlength=5)
        val = raw / np.maximum(into[dst], 1.0)  # sums into a node are at most 1
        live = analytic.triggering_distribution(5, src, dst, val, "at-most-one", [0])
        assert _same(live, analytic.general_threshold_distribution(5, src, dst, val, "linear", [0]))
    init = unde.InitSpec(mode="random", count=5)
    g = unde.graphs.directed_random(300, 4.0, seed=21)
    a = unde.ensemble(MODEL, g, {"triggering_sets": "at-most-one"}, n=3000, seed=1,
                      initial=init).scalars["cascade_size"]
    b = unde.ensemble("PM-019", g, {}, n=20_000, seed=2, initial=init).scalars["cascade_size"]
    se = math.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    assert abs(a.mean() - b.mean()) <= 4.0 * se, (a.mean(), b.mean(), se)
    assert a.mean() > 5.5  # the cascades are not trivial


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_each_distribution_has_its_threshold_function(distribution: str) -> None:
    """Sec. 4: 'every instance of the Triggering Model has an equivalent
    formulation with submodular node thresholds'.  For the three
    distributions the threshold functions are 1 - prod (1 - p), the sum of
    the weights, and p_v for any non-empty set; the two exact calculations
    (enumerated triggering sets, cascade form of the threshold model) agree."""
    for start in ([0], [2], [0, 3], [1, 4, 5]):
        live = analytic.triggering_distribution(6, SRC, DST, VAL, distribution, start, level=LEVEL)
        threshold = analytic.general_threshold_distribution(6, SRC, DST, VAL, THRESHOLD_FORM[distribution],
                                                            start, level=LEVEL)
        assert _same(live, threshold)


def test_independent_sets_are_the_independent_cascade_model() -> None:
    """Proof of Theorem 2.2: flipping every edge's coin beforehand gives the
    Independent Cascade process.  The mean cascade size equals that of the
    catalogue's Independent Cascade model (PM-015), which flips each coin
    when the attempt is made."""
    init = unde.InitSpec(mode="random", count=5)
    g = unde.graphs.directed_random(300, 4.0, seed=22)
    for p in (0.1, 0.3):
        a = unde.ensemble(MODEL, g, {"weights": "uniform", "p": p}, n=3000, seed=3,
                          initial=init).scalars["cascade_size"]
        b = unde.ensemble("PM-015", g, {"p": p}, n=20_000, seed=4, initial=init).scalars["cascade_size"]
        se = math.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
        assert abs(a.mean() - b.mean()) <= 4.0 * se, (p, a.mean(), b.mean(), se)
        assert a.mean() > 5.5


def test_only_listen_once_hears_the_first_neighbour_only() -> None:
    """Sec. 4, the Only-Listen-Once Model: 'the first neighbor of v to be
    activated causes v to become active with probability p_v, and all
    subsequent attempts to activate v deterministically fail'.  Node 3 hears
    node 0 in round 1 and node 2, which is certain to be active, in round 3:
    it is active with probability p_3 = 0.4 (not 1 - 0.6^2 = 0.64), and
    whenever it is active it became so in round 1."""
    g = unde.StaticGraph.from_edges(4, [0, 0, 1, 2], [3, 1, 2, 3], directed=True)
    p = {"triggering_sets": "all-or-none", "level": [1.0, 1.0, 1.0, 0.4]}
    runs = 20_000
    seen = final_sets(MODEL, g, p, [0], runs)
    assert set(seen) == {frozenset({0, 1, 2}), frozenset({0, 1, 2, 3})}
    assert frequency_ok(seen[frozenset({0, 1, 2, 3})], runs, 0.4)
    for seed in range(40):
        r = unde.simulate(MODEL, g, p, seed=seed, initial=unde.InitSpec(mode="nodes", nodes=[0]))
        when = r.node["activation_round"]
        assert when[:3].tolist() == [0.0, 1.0, 2.0]
        assert np.isnan(when[3]) or when[3] == 1.0


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_influence_is_submodular_and_greedy_is_within_the_bound(distribution: str) -> None:
    """Theorem 4.2: 'In every instance of the Triggering Model, the influence
    function σ(·) is submodular'; with Theorem 2.1, greedy selection of k
    nodes reaches at least 1 - 1/e of the best k-node set.  σ is computed
    exactly for every set of initial nodes of the six-node network; the
    engine's mean cascade size for the greedy set agrees with it."""
    nodes = range(6)
    subsets = [frozenset(c) for k in range(7) for c in itertools.combinations(nodes, k)]
    sigma = {s: (analytic.expected_spread(analytic.triggering_distribution(
        6, SRC, DST, VAL, distribution, s, level=LEVEL)) if s else 0.0) for s in subsets}
    for small in subsets:
        for big in subsets:
            if small <= big:
                assert sigma[small] <= sigma[big] + 1e-12  # monotone
                for v in nodes:
                    if v not in big:
                        gain_small = sigma[small | {v}] - sigma[small]
                        gain_big = sigma[big | {v}] - sigma[big]
                        assert gain_small >= gain_big - 1e-12
    for k in (1, 2, 3):
        chosen: frozenset[int] = frozenset()
        for _ in range(k):
            chosen = max((chosen | {v} for v in nodes if v not in chosen), key=lambda s: sigma[s])
        best = max(sigma[s] for s in subsets if len(s) == k)
        assert sigma[chosen] >= (1.0 - 1.0 / math.e) * best
        if k == 2:
            runs = 20_000
            seen = final_sets(MODEL, network(), params(distribution), sorted(chosen), runs)
            sizes = np.repeat([len(s) for s in seen], list(seen.values()))
            assert abs(sizes.mean() - sigma[chosen]) <= 4.0 * sizes.std(ddof=1) / math.sqrt(runs)
