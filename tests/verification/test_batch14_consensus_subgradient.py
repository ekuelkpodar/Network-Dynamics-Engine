"""Verification of the distributed subgradient method (PM-290).

Source: Nedic and Ozdaglar, 'Distributed Subgradient Methods for Multi-agent
Optimization' (authors' manuscript of October 29, 2007; IEEE Trans. Autom.
Control 54, 48 (2009)).  The source has no numerical example.  Checks: rounds
worked by hand, a second implementation of its Eq. 3, the properties its
Assumptions 1, 4 and 6 ask of the weights, its Eq. 23 for the mean estimate,
the two bounds of its Proposition 3, and two cases with a known answer (no
links; a complete network).
"""

from __future__ import annotations

import itertools
import math

import numpy as np

import unde
import unde.analytic as an
from unde.engines.e3_consensus import symmetric_weights
from unde.substrates.static import StaticGraph

MODEL = "PM-290"
GAP = "cost at the mean estimate minus the least cost"
AVERAGED = "cost at the time-averaged mean estimate minus the least cost"
FAR = "largest distance of an estimate from the mean estimate"


def test_two_rounds_by_hand() -> None:
    """A chain of three nodes: degrees 1, 2, 1, so both links carry the weight
    min(1/2, 1/3) = 1/3 and the nodes keep 2/3, 1/3, 2/3.  Targets 1, 0, -2
    and alpha = 0.1, estimates starting at 0.
    Round 1: nothing to average; steps +0.1, 0 (on its target), -0.1.
    Round 2: averages (2/3)(0.1), (1/3)(0.1) + (1/3)(-0.1) = 0, (2/3)(-0.1),
    then the same steps: 1/6, 0, -1/6."""
    g = unde.graphs.path(3)
    targets = [1.0, 0.0, -2.0]
    one = unde.simulate(MODEL, g, {"alpha": 0.1}, initial=targets, max_steps=1)
    assert np.allclose(one.node["estimate"], [0.1, 0.0, -0.1], atol=1e-15)
    two = unde.simulate(MODEL, g, {"alpha": 0.1}, initial=targets, max_steps=2)
    assert np.allclose(two.node["estimate"], [1 / 6, 0.0, -1 / 6], atol=1e-15)
    assert two.stop_reason == "step-limit" and two.scalars["rounds"] == 2
    # the sum of |x - c_i| is least at the median target, 0, where it is 3
    assert two.scalars["least_cost"] == 3.0
    assert two.scalars["optimum_low"] == two.scalars["optimum_high"] == 0.0
    # time averages of Eq. 25 after two rounds: the mean of the estimates of rounds 0 and 1
    assert np.allclose(two.node["time_averaged_estimate"], [0.05, 0.0, -0.05], atol=1e-15)


def _reference(adjacency: np.ndarray, targets: np.ndarray, alpha: float, rounds: int) -> np.ndarray:
    """Eq. 3 written out agent by agent, with the weights of Assumption 6 from
    the planned weights 1 / (n_i + 1) of Sec. 2.1.  Returns all iterates."""
    m = targets.size
    degree = adjacency.sum(axis=1)
    x = np.zeros(m)
    history = [x.copy()]
    for _ in range(rounds):
        new = np.empty(m)
        for i in range(m):
            total, kept = 0.0, 1.0
            for j in range(m):
                if j != i and adjacency[i, j]:
                    a = min(1 / (degree[i] + 1), 1 / (degree[j] + 1))
                    total += a * x[j]
                    kept -= a
            d = 1.0 if x[i] > targets[i] else -1.0 if x[i] < targets[i] else 0.0
            new[i] = kept * x[i] + total - alpha * d
        x = new
        history.append(x.copy())
    return np.array(history)


def test_matches_an_independent_implementation_of_equation_3() -> None:
    g = unde.graphs.barabasi_albert(30, 2, seed=4)
    targets = np.random.default_rng(8).normal(0.0, 1.0, 30)
    history = _reference(g.to_scipy().toarray(), targets, 0.05, 120)
    r = unde.simulate(MODEL, g, {"alpha": 0.05}, initial=targets, max_steps=120)
    assert np.allclose(r.node["estimate"], history[-1], rtol=0, atol=1e-12)
    assert np.allclose(r.node["time_averaged_estimate"], history[:-1].mean(axis=0), rtol=0, atol=1e-12)
    cost = np.abs(history.mean(axis=1)[:, None] - targets[None, :]).sum(axis=1)
    least = np.abs(np.median(targets) - targets).sum()
    assert np.allclose(r.series[GAP], cost - least, atol=1e-10)
    assert np.allclose(r.series[FAR], np.abs(history - history.mean(axis=1)[:, None]).max(axis=1), atol=1e-12)
    assert np.array_equal(r.node["target"], targets)


def test_weights_are_symmetric_and_doubly_stochastic() -> None:
    """Assumptions 1, 4 and 6: a_ij = min of the planned weights on links and 0
    elsewhere, a_ii >= eta, rows and columns sum to 1."""
    g = unde.graphs.barabasi_albert(60, 3, seed=1)
    a = symmetric_weights(g).toarray()
    adjacency = g.to_scipy().toarray() > 0
    degree = adjacency.sum(axis=1)
    eta = 1 / (degree.max() + 1)
    assert np.allclose(a, a.T) and np.allclose(a.sum(axis=0), 1) and np.allclose(a.sum(axis=1), 1)
    off = ~np.eye(60, dtype=bool)
    assert np.all(a[off & ~adjacency] == 0) and np.all(a[adjacency] >= eta - 1e-15)
    assert np.all(np.diag(a) >= eta - 1e-15)
    planned = 1 / (degree + 1)
    assert np.allclose(a[adjacency], np.minimum.outer(planned, planned)[adjacency])


def test_mean_estimate_follows_equation_23() -> None:
    """y(k+1) = y(k) - (alpha / m) sum_j d_j(k), y the mean of the estimates."""
    g = unde.graphs.watts_strogatz(25, 4, 0.2, seed=6)
    targets = np.random.default_rng(3).uniform(-1, 2, 25)
    alpha = 0.03
    runs = [unde.simulate(MODEL, g, {"alpha": alpha}, initial=targets, max_steps=k) for k in range(40, 60)]
    for before, after in itertools.pairwise(runs):
        d = np.sign(before.node["estimate"] - targets)
        assert math.isclose(after.scalars["mean_estimate"],
                            before.scalars["mean_estimate"] - alpha * d.mean(), abs_tol=1e-14)


def test_without_links_every_node_reaches_its_own_target() -> None:
    """No links: a_ii = 1 and each node minimises its own |x - c_i| with steps
    of alpha, so after |c_i| / alpha rounds it stays within alpha of c_i."""
    targets = np.array([0.5, -0.31, 0.0, 0.123, -0.7])
    alpha = 0.01
    r = unde.simulate(MODEL, StaticGraph.from_edges(5, [], []), {"alpha": alpha}, initial=targets, max_steps=90)
    assert np.all(np.abs(r.node["estimate"] - targets) < alpha)
    assert r.node["estimate"][2] == 0.0  # on its target from the start: subgradient 0
    short = unde.simulate(MODEL, StaticGraph.from_edges(5, [], []), {"alpha": alpha}, initial=targets, max_steps=20)
    # node 3 passes its target 0.123 in round 13 (0.13) and then alternates between 0.12 and 0.13
    assert np.allclose(short.node["estimate"], [0.2, -0.2, 0.0, 0.12, -0.2], atol=1e-12)
    odd = unde.simulate(MODEL, StaticGraph.from_edges(5, [], []), {"alpha": alpha}, initial=targets, max_steps=21)
    assert math.isclose(odd.node["estimate"][3], 0.13, abs_tol=1e-12)


def test_bounds_of_proposition_3_hold() -> None:
    """Proposition 3 with L = 1 (|x - c| has subgradients of size at most 1),
    B = 1 (a fixed network) and eta the smallest positive weight.  The bounds
    are far from tight; the test checks that they hold at every round and
    that the constants are those of the statement."""
    g = unde.graphs.ring(4)
    m, eta, alpha = 4, 1 / 3, 0.05
    # C_1 = 1 + m / (1 - (1 - eta^B0)^(1/B0)) x (1 + eta^-B0) / (1 - eta^B0), B0 = (m - 1) B = 3
    c1 = 1 + 4 / (1 - (1 - 1 / 27) ** (1 / 3)) * (1 + 27) / (1 - 1 / 27)
    assert math.isclose(an.subgradient_transition_constant(m, eta), c1, rel_tol=1e-12)
    assert math.isclose(an.subgradient_disagreement_bound(alpha, 1.0, m, eta), 2 * alpha * c1, rel_tol=1e-12)
    targets = np.array([0.9, -0.4, 0.3, 1.5])
    r = unde.simulate(MODEL, g, {"alpha": alpha}, initial=targets, max_steps=400)
    rounds = r.scalars["rounds"]
    assert rounds >= 50
    # (a) every estimate within 2 alpha L C_1 of the mean estimate, at all rounds
    assert r.series[FAR].max() <= an.subgradient_disagreement_bound(alpha, 1.0, m, eta)
    # (b) cost at the time-averaged mean estimate; y(0) = 0 and the minimisers are [0.3, 0.9]
    distance = 0.3
    for k in (1, 7, 50, rounds):
        bound = an.subgradient_cost_bound(k, alpha, 1.0, m, eta, distance)
        assert math.isclose(bound, m * distance**2 / (2 * alpha * k) + alpha * (1 + 8 * m * c1) / 2, rel_tol=1e-12)
        assert r.series[AVERAGED][k] <= bound
    # what the run shows is orders of magnitude inside the bounds
    assert r.series[FAR].max() < 0.2 and r.series[AVERAGED][rounds] < 0.5
    assert an.subgradient_disagreement_bound(alpha, 1.0, m, eta) > 100
    # the constant overflows for large networks and is then reported as infinite
    assert an.subgradient_transition_constant(5000, 0.01) == math.inf


def test_error_is_proportional_to_the_step_size() -> None:
    """A complete network of n nodes has all weights 1/n, so every estimate is
    the common mean minus alpha times its own subgradient: all estimates stay
    within 2 alpha of their mean.  With an odd number of nodes the best
    decision is the median target; when the mean estimate is more than alpha
    away from it, more than half of the nodes pull it back, so once there it
    stays within 2 alpha."""
    n = 31
    g = unde.graphs.complete(n)
    targets = np.random.default_rng(12).uniform(0, 1, n)
    median = float(np.median(targets))
    for alpha in (0.02, 0.002):
        r = unde.simulate(MODEL, g, {"alpha": alpha}, initial=targets, max_steps=int(40 / alpha))
        assert r.series[FAR].max() <= 2 * alpha + 1e-12
        assert r.scalars["optimum_low"] == r.scalars["optimum_high"] == median
        tail = r.series[GAP][-int(5 / alpha):]
        # cost within 2 alpha of the median: at most n x 2 alpha above the least
        assert tail.max() <= n * 2 * alpha
        assert abs(r.scalars["mean_estimate"] - median) <= 2 * alpha
        assert r.scalars["cost_gap_at_mean"] >= 0.0 and r.scalars["step_size"] == alpha


def test_estimates_settle_where_averaging_and_steps_balance() -> None:
    """With as many nodes stepping up as down the mean estimate stands still
    (Eq. 23) and the estimates converge to the solution of x = A x - alpha d:
    the run then ends by itself.  Checked on a ring of four nodes, where the
    minimisers of the cost are the interval between the two middle targets."""
    g = unde.graphs.ring(4)
    targets = np.array([0.9, -0.4, 0.3, 1.5])
    alpha = 0.05
    r = unde.simulate(MODEL, g, {"alpha": alpha}, initial=targets, max_steps=400)
    assert r.stop_reason == "absorbed" and r.scalars["rounds"] < 400
    x = r.node["estimate"]
    d = np.sign(x - targets)
    assert d.sum() == 0.0 and np.all(d != 0)
    a = symmetric_weights(g).toarray()
    # every node has two neighbours: weight 1/3 on each link and 1/3 kept
    assert np.allclose(a, (g.to_scipy().toarray() + np.eye(4)) / 3)
    assert np.allclose((np.eye(4) - a) @ x, -alpha * d, atol=1e-14)
    assert 0.3 <= r.scalars["mean_estimate"] <= 0.9 and r.scalars["cost_gap_at_mean"] < 1e-12
    assert (r.scalars["optimum_low"], r.scalars["optimum_high"]) == (0.3, 0.9)
