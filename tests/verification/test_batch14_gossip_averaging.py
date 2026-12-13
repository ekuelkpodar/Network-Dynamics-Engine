"""Verification of randomized gossip averaging (PM-235).

Source: Boyd, Ghosh, Prabhakar, Shah, 'Randomized Gossip Algorithms', IEEE
Trans. Inf. Theory 52, 2508 (2006).  The source has no simulations, so the
checks are exact small cases, its closed-form results (the mean matrix of
Eq. 25, the expectation of Eq. 35, the two bounds of Theorem 3) and a second,
independent implementation of the algorithm.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

import unde
import unde.analytic as an
from unde.engines import engine_for
from unde.engines.e3_consensus import contact_probabilities
from unde.run.config import InitSpec, StopSpec
from unde.substrates.static import StaticGraph

MODEL = "PM-235"


def _kite() -> StaticGraph:
    """Five nodes with degrees 3, 2, 3, 1, 1: a triangle 0-1-2 with a tail 2-3 and a tail 0-4."""
    return StaticGraph.from_edges(5, [0, 0, 1, 2, 0], [1, 2, 2, 3, 4])


def _runs(graph: StaticGraph, start: np.ndarray, steps: int, seeds: range, contact: str = "natural") -> np.ndarray:
    """Final node values of one run per seed (``steps`` x n clock ticks each)."""
    spec = unde.models.get(MODEL)
    engine = engine_for("E3", spec.rule)
    compiled = engine.compile(spec, graph, spec.resolve_params({"contact": contact}))
    init = InitSpec(mode="values", values=[float(v) for v in start])
    out = np.empty((len(seeds), graph.n_nodes))
    for row, seed in enumerate(seeds):
        state = engine.initialise(compiled, init, seed)
        engine.advance(state, StopSpec(max_steps=steps))
        out[row] = engine.node(state)["value"]
    return out


def test_two_nodes_agree_at_their_first_contact() -> None:
    r = unde.simulate(MODEL, unde.graphs.path(2), initial=[0.25, 1.0], seed=3)
    assert r.stop_reason == "absorbed"
    assert np.array_equal(r.node["value"], [0.625, 0.625])
    assert r.scalars["clock_ticks"] == 2 and r.scalars["average"] == 0.625
    assert r.scalars["agreed"] == 1 and r.scalars["relative_deviation"] == 0.0


@pytest.mark.parametrize("contact", ["natural", "max-degree", "metropolis"])
def test_sum_is_kept_and_values_stay_between_the_extremes(contact: str) -> None:
    g = unde.graphs.barabasi_albert(200, 2, seed=5)
    start = np.random.default_rng(1).normal(3.0, 2.0, 200)
    r = unde.simulate(MODEL, g, {"contact": contact}, initial=start, seed=7, max_steps=4)
    x = r.node["value"]
    assert r.stop_reason == "step-limit" and r.scalars["clock_ticks"] == 800
    assert math.isclose(x.sum(), start.sum(), rel_tol=1e-13)
    assert start.min() <= x.min() and x.max() <= start.max()
    assert r.scalars["relative_deviation"] < r.series["relative deviation from the average"][0]
    assert np.array_equal(r.node["initial_value"], start)


def test_contact_matrices_are_those_of_the_source() -> None:
    g = _kite()
    third, half = 1 / 3, 1 / 2
    natural = np.array([[0, third, third, 0, third], [half, 0, half, 0, 0], [third, third, 0, third, 0],
                        [0, 0, 1, 0, 0], [1, 0, 0, 0, 0]])
    assert np.allclose(contact_probabilities(g, "natural").toarray(), natural)
    adjacency = (natural > 0).astype(float)
    # maximum-degree chain (Sec. VI-B, Remark): 1 / d_max on every link
    assert np.allclose(contact_probabilities(g, "max-degree").toarray(), adjacency / 3)
    # Metropolis-Hastings (footnote 8): min(1 / d_i, 1 / d_j)
    degree = adjacency.sum(axis=1)
    metropolis = adjacency * np.minimum.outer(1 / degree, 1 / degree)
    assert np.allclose(contact_probabilities(g, "metropolis").toarray(), metropolis)
    assert np.allclose(metropolis, metropolis.T) and metropolis.sum(axis=1).max() <= 1 + 1e-15
    # with link weights the natural rule contacts in proportion to the weight
    weighted = StaticGraph.from_edges(3, [0, 0], [1, 2], [1.0, 3.0])
    assert np.allclose(contact_probabilities(weighted, "natural").toarray(),
                       [[0, 0.25, 0.75], [1, 0, 0], [1, 0, 0]])
    with pytest.raises(ValueError, match="no links"):
        unde.simulate(MODEL, StaticGraph.from_edges(3, [0], [1]), initial=[1.0, 0.0, 0.0])


@pytest.mark.parametrize("contact", ["natural", "max-degree", "metropolis"])
def test_mean_matrix_is_the_average_over_all_pairs(contact: str) -> None:
    """Eq. 24: W = (1/n) sum_ij P_ij W_ij with W_ij = I - (e_i - e_j)(e_i - e_j)^T / 2,
    against the closed form of Eqs. 7 and 25."""
    g = _kite()
    n = g.n_nodes
    p = contact_probabilities(g, contact).toarray()
    mean = np.zeros((n, n))
    for i in range(n):
        mean += (1.0 - p[i].sum()) * np.eye(n) / n  # the node contacts nobody
        for j in range(n):
            e = np.zeros(n)
            e[i], e[j] = 1.0, -1.0
            mean += p[i, j] * (np.eye(n) - np.outer(e, e) / 2) / n
    w = an.gossip_mean_matrix(p)
    assert np.allclose(w, mean, atol=1e-15)
    # Eq. 29 and the text after it: symmetric, positive semidefinite, doubly stochastic
    values = np.linalg.eigvalsh(w)
    assert np.allclose(w, w.T) and values.min() > -1e-14
    assert np.allclose(w.sum(axis=0), 1) and np.allclose(w.sum(axis=1), 1)
    assert math.isclose(values[-1], 1.0, rel_tol=1e-13)
    assert math.isclose(an.gossip_second_eigenvalue(p), values[-2], rel_tol=1e-13)
    assert math.isclose(unde.simulate(MODEL, g, {"contact": contact}, seed=1, max_steps=1)
                        .scalars["second_eigenvalue"], values[-2], rel_tol=1e-12)


def test_symmetric_contacts_give_the_mean_matrix_of_the_source() -> None:
    """After Eq. 25: if P = P^T then W = (1 - 1/n) I + P / n."""
    g = unde.graphs.ring(7)
    p = contact_probabilities(g, "natural").toarray()
    assert np.allclose(an.gossip_mean_matrix(p), (1 - 1 / 7) * np.eye(7) + p / 7)
    # on a ring lambda_2(P) = cos(2 pi / n)
    assert math.isclose(an.gossip_second_eigenvalue(p), 1 - (1 - math.cos(2 * math.pi / 7)) / 7, rel_tol=1e-12)


def test_expected_values_follow_powers_of_the_mean_matrix() -> None:
    """Eqs. 9 and 35: E x(k) = W^k x(0).  4000 runs of 2 x 5 = 10 ticks on the
    kite; every node's sample mean must lie within 5 standard errors (five
    comparisons; a false alarm has probability below 3e-6)."""
    g = _kite()
    start = np.array([1.0, 0.0, 0.0, 2.0, -1.0])
    finals = _runs(g, start, 2, range(4000))
    w = an.gossip_mean_matrix(contact_probabilities(g, "natural").toarray())
    expected = np.linalg.matrix_power(w, 10) @ start
    error = finals.std(axis=0, ddof=1) / math.sqrt(finals.shape[0])
    assert np.all(np.abs(finals.mean(axis=0) - expected) < 5 * error)
    assert error.max() < 0.02  # the comparison resolves the change from the start (up to 0.6)
    assert np.abs(expected - start).max() > 0.5
    assert np.allclose(finals.sum(axis=1), start.sum())


def test_second_moment_on_a_complete_graph_is_exact() -> None:
    """On the complete graph every vector orthogonal to 1 is an eigenvector of
    W with lambda_2 = 1 - 1/(n - 1), so Eq. 30 holds with equality:
    E |x(k) - average|^2 = lambda_2^k |x(0) - average|^2.  (Directly: a tick
    averages a uniformly random pair, which removes (x_i - x_j)^2 / 2.)"""
    n, steps = 6, 2
    g = unde.graphs.complete(n)
    p = contact_probabilities(g, "natural").toarray()
    lam2 = an.gossip_second_eigenvalue(p)
    assert math.isclose(lam2, 1 - 1 / (n - 1), rel_tol=1e-12)
    start = np.array([0.0, 1.0, 4.0, -2.0, 0.5, 3.0])
    ens = unde.ensemble(MODEL, g, n=6000, initial=start, seed=11, max_steps=steps)
    squared = (ens.scalars["relative_deviation"] * np.linalg.norm(start)) ** 2
    expected = lam2 ** (steps * n) * float(((start - start.mean()) ** 2).sum())
    error = squared.std(ddof=1) / math.sqrt(squared.size)
    assert abs(squared.mean() - expected) < 4 * error  # one comparison at 4 standard errors
    assert error < 0.03 * expected


def test_upper_bound_of_theorem_3() -> None:
    """Lemma 2: after K* = 3 log(1/eps) / log(1/lambda_2) ticks the relative
    deviation is at least eps with probability at most eps, for any start."""
    g = unde.graphs.ring(8)
    eps = 0.2
    lam2 = an.gossip_second_eigenvalue(contact_probabilities(g, "natural").toarray())
    low, high = an.gossip_averaging_time_bounds(lam2, eps)
    assert math.isclose(high, 3 * math.log(1 / eps) / math.log(1 / lam2)) and math.isclose(high, 6 * low)
    steps = math.ceil(high / 8)
    for start in (np.array([1.0, 0, 0, 0, 0, 0, 0, 0]), np.array([1.0, -1, 1, -1, 1, -1, 1, -1]),
                  np.array([1.0, 1, 1, 1, -1, -1, -1, -1])):
        ens = unde.ensemble(MODEL, g, n=1500, initial=start, seed=2, max_steps=steps)
        assert np.mean(ens.scalars["relative_deviation"] >= eps) <= eps


def test_lower_bound_of_theorem_3() -> None:
    """Lemma 3: from x(0) = (1/sqrt 2)(1/sqrt n + v_2), v_2 an eigenvector of
    the second eigenvalue, the relative deviation is still at least eps with
    probability above eps before K_* = 0.5 log(1/eps) / log(1/lambda_2) ticks."""
    n, eps = 10, 0.05
    g = unde.graphs.ring(n)
    w = an.gossip_mean_matrix(contact_probabilities(g, "natural").toarray())
    values, vectors = np.linalg.eigh(w)
    low, _ = an.gossip_averaging_time_bounds(float(values[-2]), eps)
    steps = int(low // n)
    assert steps >= 5 and steps * n < low
    start = (np.ones(n) / math.sqrt(n) + vectors[:, -2]) / math.sqrt(2)
    assert math.isclose(np.linalg.norm(start), 1.0)
    ens = unde.ensemble(MODEL, g, n=1500, initial=start, seed=4, max_steps=steps)
    assert np.mean(ens.scalars["relative_deviation"] >= eps) > eps
    # Eq. 37: E |y(k)|^2 >= lambda_2^(2k) / 2
    squared = ens.scalars["relative_deviation"] ** 2
    floor = float(values[-2]) ** (2 * steps * n) / 2
    assert squared.mean() + 4 * squared.std(ddof=1) / math.sqrt(squared.size) > floor


def _reference(p: np.ndarray, start: np.ndarray, ticks: int, rng: np.random.Generator) -> float:
    """The algorithm A(P) written directly from Sec. I-A; returns the relative deviation."""
    n = start.size
    x = start.copy()
    stay = 1.0 - p.sum(axis=1)
    for _ in range(ticks):
        i = int(rng.integers(n))
        j = int(rng.choice(n + 1, p=np.append(p[i], max(stay[i], 0.0)) / (p[i].sum() + max(stay[i], 0.0))))
        if j < n:
            x[i] = x[j] = (x[i] + x[j]) / 2
    return float(np.linalg.norm(x - start.mean()) / np.linalg.norm(start))


@pytest.mark.parametrize("contact", ["natural", "max-degree", "metropolis"])
def test_matches_an_independent_implementation_in_distribution(contact: str) -> None:
    """The relative deviation after 15 ticks on the kite, 3000 runs of the
    engine against 3000 of a plain implementation with another generator:
    two-sample Kolmogorov-Smirnov test, rejected only below p = 0.001."""
    g = _kite()
    start = np.array([1.0, 0.0, 0.0, 2.0, -1.0])
    ens = unde.ensemble(MODEL, g, {"contact": contact}, n=3000, initial=start, seed=21, max_steps=3)
    p = contact_probabilities(g, contact).toarray()
    rng = np.random.default_rng(99)
    reference = np.array([_reference(p, start, 15, rng) for _ in range(3000)])
    assert stats.ks_2samp(ens.scalars["relative_deviation"], reference).pvalue > 0.001
    assert abs(ens.scalars["relative_deviation"].mean() - reference.mean()) < 0.02


def test_starting_conditions_and_the_end_of_a_run() -> None:
    g = unde.graphs.random_regular(40, 3, seed=2)
    r = unde.simulate(MODEL, g, initial=InitSpec(mode="random-values"), seed=5)
    assert r.stop_reason == "absorbed" and r.scalars["agreed"] == 1
    assert np.allclose(r.node["value"], r.scalars["average"], atol=1e-11)
    assert math.isclose(r.scalars["average"], r.node["initial_value"].mean(), rel_tol=1e-12)
    # Theorem 11's start: one node holds 1, the others 0; all end at 1/n
    one = unde.simulate(MODEL, g, initial=[7], seed=5)
    assert one.node["initial_value"][7] == 1.0 and one.node["initial_value"].sum() == 1.0
    assert np.allclose(one.node["value"], 1 / 40, atol=1e-12)
    # same seed, same run
    again = unde.simulate(MODEL, g, initial=InitSpec(mode="random-values"), seed=5)
    assert np.array_equal(again.node["value"], r.node["value"]) and again.t[-1] == r.t[-1]
    # two separate parts: each reaches its own average and the run cannot end
    parts = StaticGraph.from_edges(4, [0, 2], [1, 3])
    split = unde.simulate(MODEL, parts, initial=[1.0, 0.0, 5.0, 3.0], seed=1, max_steps=50)
    assert split.stop_reason == "step-limit" and np.allclose(split.node["value"], [0.5, 0.5, 4.0, 4.0])
    assert math.isclose(split.scalars["second_eigenvalue"], 1.0, rel_tol=1e-12)
