"""Verification of the influence graph of cascading outages (PM-129, engine E6).

Source: Hines, Dobson, Rezaei, "Cascading power outages propagate locally in
an influence graph that is not the actual grid topology", IEEE Trans. Power
Systems 32(2), 2017 (arXiv 1508.01775).  The checks are of three kinds:
closed forms of the source (its Eqs. 14, 20 and the identities 7 and 8),
exact calculations made here independently of the engine (joint probabilities
of two components, the size distribution on the uniform graph), and the
numbers the source prints for a simple branching process with 2896
components (its Sec. IV-C).  The source's other numbers rest on cascade data
that are not in the paper and are not tested.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import unde
from unde import analytic
from unde.engines import engine_for
from unde.engines.e6_influence import estimate_influence_graph, influence_probabilities
from unde.run.config import StopSpec

TRIALS = (None, "every-component")


def _sizes(graph: unde.StaticGraph, params: dict[str, object], n: int, seed: int, nodes: list[int],
           variant: str | None = None) -> np.ndarray:
    out = unde.ensemble("PM-129", graph, params, n=n, seed=seed, variant=variant,
                        initial=unde.InitSpec(mode="nodes", nodes=nodes))
    return np.asarray(out.scalars["cascade_size"])


def _binomial_ok(count: int, n: int, p: float, sigmas: float = 4.5) -> bool:
    """Whether a count is within ``sigmas`` standard deviations of Binomial(n, p)."""
    return abs(count - n * p) <= sigmas * math.sqrt(n * p * (1.0 - p)) + 1e-9


@pytest.mark.parametrize("variant", TRIALS, ids=["one-component", "every-component"])
def test_next_generation_of_one_outage_follows_equation_14(variant: str | None) -> None:
    """One outage with rate L and influences g on three components: each goes
    out next with probability 1 - exp(-L g) (Eq. 14) under both readings of a
    trial.  Two of them go out together with the product of their
    probabilities when a trial marks one component (their marks are
    independent Poisson numbers), and with
    1 - e^(-L g1) - e^(-L g2) + e^(-L (g1 + g2 - g1 g2)) when a trial tests
    every component (given k trials both escape with ((1 - g1)(1 - g2))^k)."""
    rate, weights = 1.7, np.array([1.0, 3.0, 4.0])
    g = weights / weights.sum()
    graph = unde.StaticGraph.from_edges(4, [0, 0, 0], [1, 2, 3], weights, directed=True)
    assert influence_probabilities(graph) == pytest.approx(g)
    h = analytic.influence_matrix(np.vstack([np.concatenate(([0.0], g)), np.zeros((3, 4))]), rate)[0, 1:]
    assert h == pytest.approx(1.0 - np.exp(-rate * g))
    runs = 40_000
    out = np.zeros((runs, 3), bool)
    # the engine is driven directly: one compiled model, one state per seed
    spec = unde.models.get("PM-129")
    engine = engine_for(spec.engine, spec.rule_for(variant))
    compiled = engine.compile(spec, graph, spec.resolve_params({"lambda0": rate}), variant)
    start = unde.InitSpec(mode="nodes", nodes=[0])
    for r in range(runs):
        state = engine.initialise(compiled, start, 1000 + r)
        assert engine.advance(state, StopSpec()) == "absorbed"
        out[r] = engine.node(state)["generation"][1:] == 1
    for j in range(3):
        assert _binomial_ok(int(out[:, j].sum()), runs, float(h[j]))
    for a, b in ((0, 1), (0, 2), (1, 2)):
        if variant is None:
            both = float(h[a] * h[b])
        else:
            both = float(1.0 - np.exp(-rate * g[a]) - np.exp(-rate * g[b])
                         + np.exp(-rate * (g[a] + g[b] - g[a] * g[b])))
            assert both > h[a] * h[b] + 0.01  # the two readings differ measurably here
        assert _binomial_ok(int((out[:, a] & out[:, b]).sum()), runs, both)


@pytest.mark.parametrize("variant", TRIALS, ids=["one-component", "every-component"])
def test_expected_cascade_size_on_a_tree_is_equation_20(variant: str | None) -> None:
    """On an influence graph that is a tree directed away from the initial
    outage no component can be reached twice, so the sum of
    a = p0 + p0 H0 (I - H1)^-1 (Eq. 20) is the exact expected cascade size."""
    # node 0 -> 1, 2, 3; 1 -> 4, 5; 2 -> 6; 4 -> 7, 8
    src = [0, 0, 0, 1, 1, 2, 4, 4]
    dst = [1, 2, 3, 4, 5, 6, 7, 8]
    w = [2.0, 1.0, 1.0, 1.0, 3.0, 1.0, 1.0, 1.0]
    graph = unde.StaticGraph.from_edges(9, src, dst, w, directed=True)
    first = 2.5
    later = np.array([0.0, 1.2, 0.7, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0])
    g = np.zeros((9, 9))
    g[src, dst] = influence_probabilities(graph)
    assert g.sum(axis=1)[[0, 1, 2, 4]] == pytest.approx(1.0)
    p0 = np.zeros(9)
    p0[0] = 1.0
    a = analytic.influence_expected_outages(p0, analytic.influence_matrix(g, first),
                                            analytic.influence_matrix(g, later))
    # the same by hand: a component goes out if its parent does and then marks it
    h0 = 1.0 - np.exp(-first * g[0])
    by_hand = np.zeros(9)
    by_hand[0] = 1.0
    by_hand[[1, 2, 3]] = h0[[1, 2, 3]]
    for parent, child in ((1, 4), (1, 5), (2, 6), (4, 7), (4, 8)):
        by_hand[child] = by_hand[parent] * (1.0 - math.exp(-later[parent] * g[parent, child]))
    assert a == pytest.approx(by_hand)
    runs = 40_000
    sizes = _sizes(graph, {"lambda0": first, "lambda1": later.tolist()}, runs, 5, [0], variant)
    assert sizes.mean() == pytest.approx(a.sum(), abs=4.5 * sizes.std() / math.sqrt(runs))


@pytest.mark.parametrize("variant", TRIALS, ids=["one-component", "every-component"])
def test_a_component_goes_out_only_once(variant: str | None) -> None:
    """Two components that influence only each other: the second goes out
    with probability 1 - exp(-L0) whatever the later rate, the first is not
    counted again, and the cascade stops after generation 1.  On a ring with
    huge rates every component goes out exactly once."""
    pair = unde.StaticGraph.from_edges(2, [0, 1], [1, 0], directed=True)
    runs = 20_000
    sizes = _sizes(pair, {"lambda0": 0.6, "lambda1": 50.0}, runs, 2, [0], variant)
    assert set(np.unique(sizes)) == {1, 2}
    assert _binomial_ok(int((sizes == 2).sum()), runs, 1.0 - math.exp(-0.6))
    ring = unde.graphs.ring(30)
    res = unde.simulate("PM-129", ring, {"lambda0": 200.0, "lambda1": 200.0}, seed=1, variant=variant,
                        initial=unde.InitSpec(mode="nodes", nodes=[0]))
    assert res.scalars["cascade_size"] == 30 and res.scalars["last_generation"] == 15
    assert sorted(res.node["generation"].tolist()) == sorted([0, 15] + 2 * list(range(1, 15)))
    assert res.series["outages so far"][-1] == 30 and res.series["outages in this generation"][-1] == 0


@pytest.mark.parametrize("variant", TRIALS, ids=["one-component", "every-component"])
def test_uniform_graph_matches_the_exact_size_distribution(variant: str | None) -> None:
    """Every component influences every other equally: the numbers of
    components out and newly out form a Markov chain whose size distribution
    is computed exactly, without the engine, by
    ``influence_uniform_size_tail``.  Two initial outages, different rates
    for the initial and the later generations."""
    n, first, later, runs = 25, 1.4, 0.85, 40_000
    trial = "one-component" if variant is None else variant
    sizes = _sizes(unde.graphs.complete(n), {"lambda0": first, "lambda1": later}, runs, 9, [3, 17], variant)
    assert sizes.min() == 2
    for size in (3, 5, 8, 12, 18):
        exact = analytic.influence_uniform_size_tail(n, first, later, 2, size, trial)
        assert _binomial_ok(int((sizes >= size).sum()), runs, exact), size
    # the two readings give different distributions (0.749 against 0.622 for five or more
    # outages), so each run above tests its own reading
    one = analytic.influence_uniform_size_tail(n, first, later, 2, 5, "one-component")
    every = analytic.influence_uniform_size_tail(n, first, later, 2, 5, "every-component")
    assert one == pytest.approx(0.749, abs=5e-4) and every == pytest.approx(0.622, abs=5e-4)
    # two components: the other one goes out with probability 1 - exp(-rate) in both readings
    for kind in ("one-component", "every-component"):
        assert analytic.influence_uniform_size_tail(2, 0.9, 5.0, 1, 2, kind) == pytest.approx(1 - math.exp(-0.9))


def test_simple_branching_numbers_of_the_source() -> None:
    """Sec. IV-C of the source: 'a simple branching process, with one
    initiating outage and 2896 components, has probability 0.05 of producing
    a cascade of size 50 or larger at λ = 0.92.  If this rate is reduced to
    λ = 0.79 ... the probability of a cascade of 50 or more is reduced by 85%
    and the probability of a cascade of size 100 or more is reduced by 96%.'

    With one component marked per trial, the uniform influence graph on 2896
    components is that process (Poisson offspring, each a component chosen
    uniformly, repeats dropped).  The exact values agree with the printed
    ones to one unit of their last digit, and the engine agrees with the
    exact values."""
    n = 2896
    tail = {(lam, size): analytic.influence_uniform_size_tail(n, lam, lam, 1, size)
            for lam in (0.92, 0.79) for size in (50, 100)}
    assert tail[0.92, 50] == pytest.approx(0.05, abs=0.005)
    assert 1.0 - tail[0.79, 50] / tail[0.92, 50] == pytest.approx(0.85, abs=0.01)
    assert 1.0 - tail[0.79, 100] / tail[0.92, 100] == pytest.approx(0.96, abs=0.01)
    # without the limit on the number of components (the Borel distribution) the same to rounding
    free = {key: analytic.poisson_branching_size_tail(*key) for key in tail}
    assert free[0.92, 50] == pytest.approx(0.05, abs=0.005)
    assert 1.0 - free[0.79, 50] / free[0.92, 50] == pytest.approx(0.85, abs=0.01)
    assert 1.0 - free[0.79, 100] / free[0.92, 100] == pytest.approx(0.96, abs=0.01)
    assert all(tail[key] < free[key] for key in tail)
    graph = unde.graphs.complete(n)
    runs = 20_000
    for lam in (0.92, 0.79):
        sizes = _sizes(graph, {"lambda0": lam, "lambda1": lam}, runs, 21, [0])
        for size in (50, 100):
            assert _binomial_ok(int((sizes >= size).sum()), runs, tail[lam, size]), (lam, size)
    # the other reading of a trial does not give these numbers: the fall is about 70%, not 85%
    every = {lam: analytic.influence_uniform_size_tail(n, lam, lam, 1, 50, "every-component")
             for lam in (0.92, 0.79)}
    assert 1.0 - every[0.79] / every[0.92] == pytest.approx(0.70, abs=0.02)


def test_estimates_of_the_worked_example_and_the_propagation_identities() -> None:
    """Sec. II-A.  The source's example: i fails with one other component j
    in generation 0 and generation 1 has three outages: 1.5 effective
    children for each, and P is increased for both.  Then, on random cascade
    data, the P-weighted averages of the estimated rates equal the overall
    propagation rates (Eqs. 6 and 7), and the counters of each parent add up
    to its number of children."""
    est = estimate_influence_graph([[[0, 1], [2, 3, 4]]], 5)
    assert est["parents0"].tolist() == [1, 1, 0, 0, 0] and est["children0"].tolist() == [1.5, 1.5, 0, 0, 0]
    assert est["lambda0"][:2].tolist() == [1.5, 1.5] and np.isnan(est["lambda0"][2:]).all()
    assert est["counters"][0, 2:].tolist() == [0.5, 0.5, 0.5] and est["counters"][1, 2:].tolist() == [0.5] * 3
    assert est["counters"].sum() == 3.0 and np.isnan(est["lambda1"]).all()

    rng = np.random.default_rng(7)
    n = 12
    cascades = []
    for _ in range(300):
        order = rng.permutation(n)
        cuts = np.sort(rng.choice(np.arange(1, n), size=int(rng.integers(0, 5)), replace=False))
        used = int(rng.integers(1, n + 1))
        cascades.append([part.tolist() for part in np.split(order[:used], cuts[cuts < used])])
    last = max(len(c) for c in cascades) - 1
    z = np.zeros(last + 2)
    for c in cascades:
        for m, generation in enumerate(c):
            z[m] += len(generation)
    est = estimate_influence_graph(cascades, n)
    p0, p1 = est["parents0"], est["parents1"]
    assert p0.sum() == z[0] and p1.sum() == z[1:last].sum()
    assert np.nansum(est["lambda0"] * p0) / p0.sum() == pytest.approx(z[1] / z[0])  # Eq. 6
    assert np.nansum(est["lambda1"] * p1) / p1.sum() == pytest.approx(z[2:last + 1].sum() / z[1:last].sum())
    assert est["counters"].sum(axis=1) == pytest.approx(est["children0"] + est["children1"])
    pooled = estimate_influence_graph(cascades, n, split=False)
    assert np.array_equal(pooled["lambda0"], pooled["lambda1"], equal_nan=True)
    assert (np.nansum(pooled["lambda0"] * pooled["parents0"]) / pooled["parents0"].sum()
            == pytest.approx(z[1:last + 1].sum() / z[:last].sum()))
    assert np.array_equal(pooled["counters"], est["counters"])
    # the counters are the link weights of the influence graph: rows normalised by the engine
    graph = unde.StaticGraph.from_scipy(est["counters"], directed=True)
    g = np.zeros((n, n))
    g[np.repeat(np.arange(n), np.diff(graph.indptr)), graph.indices] = influence_probabilities(graph)
    rows = est["counters"].sum(axis=1)
    assert g[rows > 0] == pytest.approx(est["counters"][rows > 0] / rows[rows > 0, None])  # Eq. 8
    with pytest.raises(ValueError, match="distinct"):
        estimate_influence_graph([[[0, 0]]], 3)


def test_criticality_equals_the_rank_one_update_formula() -> None:
    """alpha_j is computed as the difference of Eq. 20 before and after
    lowering column j of H0 and H1 (Eqs. 21 and 22).  The source's closed
    form, Eq. 23, gives the same once the e_i printed in the numerator of its
    second term is read as e_j; as printed, with any other index, it does
    not."""
    rng = np.random.default_rng(4)
    n = 7
    g = rng.random((n, n)) * (rng.random((n, n)) < 0.5)
    np.fill_diagonal(g, 0.0)
    g[0, 1] = 1.0
    g /= g.sum(axis=1, keepdims=True)
    h0 = analytic.influence_matrix(g, rng.uniform(0.5, 2.0, n))
    h1 = analytic.influence_matrix(g, rng.uniform(0.1, 0.9, n))
    p0 = np.full(n, 0.001)
    inv = np.linalg.inv(np.eye(n) - h1)
    a = analytic.influence_expected_outages(p0, h0, h1)
    assert a == pytest.approx(p0 + p0 @ h0 @ inv)
    assert a.sum() == pytest.approx(sum((p0 @ h0 @ np.linalg.matrix_power(h1, m)).sum()
                                        for m in range(400)) + p0.sum())  # Eq. 19
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        d0, d1 = 0.5 * h0[:, j], 0.5 * h1[:, j]
        second = (p0 @ (h0 - np.outer(d0, e))) @ (inv @ np.outer(d1, e) @ inv) / (1.0 + e @ inv @ d1)
        closed = (p0 @ d0) * (e @ inv) + second
        assert analytic.influence_criticality(p0, h0, h1, j) == pytest.approx(closed.sum())
        wrong = np.zeros(n)
        wrong[(j + 1) % n] = 1.0
        misprint = (p0 @ d0) * (e @ inv) + (p0 @ (h0 - np.outer(d0, e))) @ (
            inv @ np.outer(d1, wrong) @ inv) / (1.0 + e @ inv @ d1)
        if d1.any():
            assert abs(misprint.sum() - closed.sum()) > 1e-9
    # a component that nothing influences has alpha = 0 (the source's remark on its 6-bus case)
    g[:, 3] = 0.0
    assert analytic.influence_criticality(p0, analytic.influence_matrix(g, 1.0),
                                          analytic.influence_matrix(g, 0.5), 3) == 0.0
    with pytest.raises(ValueError, match="diverges"):
        analytic.influence_expected_outages(p0, h0, analytic.influence_matrix(np.ones((n, n)) / n, 50.0))


def test_equation_20_bounds_the_simulated_size_when_components_can_be_reached_twice() -> None:
    """On a graph with cycles Eq. 20 adds the probabilities of all the ways a
    component can be marked (the source's Eq. 15, a union bound) and counts a
    component every time, so its sum is an upper estimate of the mean cascade
    size, under both readings of a trial."""
    graph = unde.graphs.erdos_renyi(60, 5, seed=2)
    n = graph.n_nodes
    g = np.zeros((n, n))
    g[np.repeat(np.arange(n), np.diff(graph.indptr)), graph.indices] = influence_probabilities(graph)
    p0 = np.zeros(n)
    p0[5] = 1.0
    for rate in (0.3, 0.8):
        h = analytic.influence_matrix(g, rate)
        estimate = float(analytic.influence_expected_outages(p0, h, h).sum())
        for variant in TRIALS:
            sizes = _sizes(graph, {"lambda0": rate, "lambda1": rate}, 20_000, 8, [5], variant)
            assert sizes.mean() <= estimate + 4.5 * sizes.std() / math.sqrt(sizes.size)
            print(f"rate {rate} {variant or 'one-component'}: Eq. 20 gives {estimate:.4f}, "
                  f"simulated mean {sizes.mean():.4f}")
