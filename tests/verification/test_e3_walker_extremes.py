"""Verification of PM-204 Extreme events of random walkers (walker-load rule
of engine E3).

Source: Kishore, Santhanam, Amritkar, 'Extreme events on complex networks',
Phys. Rev. Lett. 106, 188701 (2011), read as arXiv:1102.1789v1.  W independent
walkers do the standard random walk; a node of degree K holds a binomial number
of them with p = K / 2E (Eqs. 2-4); it has an extreme event when it holds more
than q = <f> + m sigma (Eqs. 8-9).
"""

from __future__ import annotations

from fractions import Fraction
from math import comb, floor, sqrt

import numpy as np
from numpy.typing import NDArray
from scipy.special import betainc
from scipy.stats import binom

from unde import analytic, ensemble, simulate
from unde.engines.e3_walkers import move, n_walkers, thresholds
from unde.substrates import barabasi_albert
from unde.substrates.static import StaticGraph

Floats = NDArray[np.float64]

# a triangle 0-1-2 with a tail 2-3-4: connected, not bipartite, degrees 2, 2, 3, 2, 1
_SRC, _DST = [0, 0, 1, 2, 3], [1, 2, 2, 3, 4]


def _small() -> StaticGraph:
    return StaticGraph.from_edges(5, _SRC, _DST)


def _transition(g: StaticGraph) -> Floats:
    a = g.to_scipy().toarray()
    return np.asarray(a / a.sum(axis=1, keepdims=True), np.float64)


def test_step_is_the_standard_random_walk() -> None:
    """One step sends a walker to each neighbour of its node with probability
    1 / K and nowhere else (the source's transition probability A_ij / K_i)."""
    g = _small()
    degree = np.asarray(g.out_degree, np.int64)
    rng = np.random.default_rng(11)
    n_each = 60_000
    start = np.repeat(np.arange(5), n_each)
    after = move(start, np.asarray(g.indptr, np.int64), g.indices, degree, rng)
    counts = np.zeros((5, 5))
    np.add.at(counts, (start, after), 1)
    expected = _transition(g) * n_each
    assert np.all(counts[expected == 0] == 0)
    # each row is a multinomial sample: chi-square with (K - 1) degrees of freedom per node
    chi2 = float(((counts - expected)[expected > 0] ** 2 / expected[expected > 0]).sum())
    dof = int((degree - 1).sum())
    assert chi2 < dof + 5 * sqrt(2 * dof), chi2


def test_load_distribution_matches_exact_markov_chain() -> None:
    """Expected number of extreme events in the first T steps against the exact
    value from the Markov chain: with independent walkers each started from the
    distribution u, the load of node j at step t is binomial with probability
    (u P^t)_j.  Both kinds of start."""
    g = _small()
    per_link, m = 1.2, 0.5
    walkers = n_walkers(per_link, g.n_edges)
    assert walkers == 6
    degree = g.out_degree.astype(float)
    p_stat = degree / degree.sum()
    q = walkers * p_stat + m * np.sqrt(walkers * p_stat * (1 - p_stat))
    trans = _transition(g)
    n_runs = 6000
    for start, u in (("uniform", np.full(5, 0.2)), ("stationary", p_stat)):
        for steps in (1, 2, 5):
            exact, dist = 0.0, u.copy()
            per_step = []
            for _ in range(steps):
                dist = dist @ trans
                per_step.append(float(binom.sf(np.floor(q), walkers, dist).sum()))
                exact += per_step[-1]
            if start == "stationary":  # the stationary start stays stationary
                assert np.allclose(per_step, per_step[0], rtol=1e-12)
            e = ensemble("PM-204", g, {"walkers_per_link": per_link, "threshold": m, "start": start},
                         n=n_runs, seed=5, max_steps=steps)
            got = e.scalars["extreme_events"].astype(float)
            assert set(e.scalars["walkers"].tolist()) == {walkers}
            err = got.std(ddof=1) / sqrt(n_runs)
            assert abs(got.mean() - exact) < 4 * err, (start, steps, got.mean(), exact, err)


def test_load_mean_and_variance_of_eq_4() -> None:
    """Eq. 4: the load of a node has mean W K / 2E and variance
    W (K / 2E)(1 - K / 2E).  Independent runs, each observed after one step."""
    g = barabasi_albert(300, 3, seed=2)
    n_runs = 400
    loads = np.array([simulate("PM-204", g, seed=9, realisation=r, max_steps=1).node["final_load"]
                      for r in range(n_runs)], float)
    walkers = n_walkers(2.0, g.n_edges)
    assert np.all(loads.sum(axis=1) == walkers)  # walkers are neither created nor lost
    mean, var = analytic.walker_load_moments(g, walkers)
    k = g.out_degree
    assert np.allclose(mean, walkers * k / (2 * g.n_edges)) and np.isclose(mean.sum(), walkers)
    z = (loads.mean(axis=0) - mean) / np.sqrt(var / n_runs)
    assert np.abs(z).max() < 4.5, np.abs(z).max()  # 300 nodes: chance of a false alarm about 0.2 %
    assert abs(z.mean()) < 4 / sqrt(z.size)
    # pooled variance: each node's sample variance has relative error sqrt(2 / (R - 1))
    ratio = float(loads.var(axis=0, ddof=1).sum() / var.sum())
    assert abs(ratio - 1.0) < 5 * sqrt(2.0 / (n_runs - 1) / k.size), ratio


def test_event_probability_formula_is_eq_9() -> None:
    """F(K) against (a) the incomplete Beta function of Eq. 9 for the network
    of the source's figures and (b) the binomial sum of Eq. 8 in exact
    fractions for a small case."""
    n_links = 19815                      # Fig. 1 caption
    walkers = 2 * n_links
    k = np.arange(1, 400)
    for m in (2.0, 3.0, 4.0, 5.0):       # thresholds of Fig. 2
        p = k / (2 * n_links)
        q = np.floor(walkers * p + m * np.sqrt(walkers * p * (1 - p)))
        eq9 = betainc(q + 1, walkers - q, p)
        got = analytic.extreme_event_probability(k, n_links, walkers, m)
        assert np.allclose(got, eq9, rtol=1e-9, atol=0)
    n_links, walkers, m = 7, 11, 1.0
    for deg in range(1, 7):
        p = Fraction(deg, 2 * n_links)
        q = floor(walkers * float(p) + m * sqrt(walkers * float(p) * (1 - float(p))))
        tail = sum(comb(walkers, j) * p ** j * (1 - p) ** (walkers - j) for j in range(q + 1, walkers + 1))
        assert np.isclose(analytic.extreme_event_probability(deg, n_links, walkers, m), float(tail),
                          rtol=1e-12)
    mean, sd, thr = thresholds(np.array([3, 4, 7]), 11, 1.0)
    assert np.allclose(thr, mean + sd) and np.allclose(mean, 11 * np.array([3, 4, 7]) / 14)


def _event_counts(g: StaticGraph, m: float, steps: int, runs: int, seed: int) -> tuple[Floats, int]:
    total = np.zeros(g.n_nodes)
    for r in range(runs):
        res = simulate("PM-204", g, {"threshold": m}, seed=seed, realisation=r, max_steps=steps)
        total += res.node["extreme_event_count"]
        assert res.scalars["extreme_events"] == int(res.node["extreme_event_count"].sum())
        assert np.allclose(res.series["extreme load"][1:].sum(), res.scalars["extreme_events"])
    return total, steps * runs


def test_simulated_event_rate_matches_eq_9() -> None:
    """Simulated share of steps with an extreme event, by degree, against
    Eq. 9, on a scale-free network (Barabasi-Albert; the source's has degree
    exponent 2.2 and 5000 nodes) with its settings W = 2E, m = 4 (Fig. 1a)."""
    g = barabasi_albert(3000, 4, seed=4)
    counts, n_obs = _event_counts(g, 4.0, steps=1500, runs=8, seed=21)
    k = g.out_degree
    walkers = n_walkers(2.0, g.n_edges)
    f = analytic.extreme_event_probability(k, g.n_edges, walkers, 4.0)
    # all nodes together
    expected = float(f.sum() * n_obs)
    assert abs(counts.sum() - expected) < 4 * sqrt(expected), (counts.sum(), expected)
    # degree by degree, for the degrees with enough nodes; counts are close to Poisson
    zs = []
    for deg in np.unique(k):
        sel = k == deg
        exp_deg = float(f[sel].sum() * n_obs)
        if exp_deg >= 50:
            zs.append((counts[sel].sum() - exp_deg) / sqrt(exp_deg))
    z = np.asarray(zs)
    assert z.size >= 8
    assert np.abs(z).max() < 4.5 and abs(z.mean()) < 4 / sqrt(z.size), z


def test_low_degree_nodes_have_more_extreme_events_as_in_fig_1() -> None:
    """The source's central result (Fig. 1, abstract): nodes with K < 20 have
    extreme events more often than nodes with K > 100.  Checked on the formula
    with the figure's numbers and on a simulated scale-free network."""
    n_links = 19815
    f = analytic.extreme_event_probability(np.arange(3, 244), n_links, 2 * n_links, 4.0)
    k = np.arange(3, 244)
    low, high = f[k < 20], f[k > 100]
    assert low.mean() > 2 * high.mean()
    assert 0.0002 < low.mean() < 0.001 and f.max() < 0.0012  # the range of the figure's axis
    g = barabasi_albert(3000, 4, seed=4)
    deg = g.out_degree
    assert (deg > 100).sum() >= 2
    counts, n_obs = _event_counts(g, 4.0, steps=1500, runs=8, seed=22)
    rate_low = counts[deg < 20].sum() / ((deg < 20).sum() * n_obs)
    rate_high = counts[deg > 100].sum() / ((deg > 100).sum() * n_obs)
    assert rate_low > rate_high, (rate_low, rate_high)
    # hubs carry far more load all the same
    res = simulate("PM-204", g, seed=1, max_steps=200)
    assert res.node["mean_load"][deg > 100].min() > 5 * res.node["mean_load"][deg < 20].max()


def test_mean_recurrence_time_is_one_over_f() -> None:
    """Text below Eq. 10: the mean time between extreme events on a node is
    1 / F(K).  A lower threshold (m = 2) makes events frequent enough to time."""
    g = barabasi_albert(200, 3, seed=6)
    steps = 40_000
    res = simulate("PM-204", g, {"threshold": 2.0}, seed=3, max_steps=steps)
    k = g.out_degree
    walkers = n_walkers(2.0, g.n_edges)
    tau = analytic.extreme_event_recurrence_time(k, g.n_edges, walkers, 2.0)
    assert np.allclose(tau, 1.0 / analytic.extreme_event_probability(k, g.n_edges, walkers, 2.0))
    got = res.node["mean_recurrence_time"]
    events = res.node["extreme_event_count"]
    assert events.min() > 100
    # a node's mean gap over n gaps of a memoryless process has relative error about 1 / sqrt(n)
    z = (got - tau) / (tau / np.sqrt(events - 1))
    assert np.abs(z).max() < 4.5 and abs(z.mean()) < 4 / sqrt(z.size), (np.abs(z).max(), z.mean())
