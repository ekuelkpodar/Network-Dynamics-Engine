"""Verification of PM-112, echo-chamber radicalization (Baumann, Lorenz-Spreen,
Sokolov, Starnini, Phys. Rev. Lett. 124, 048301 (2020); arXiv:1906.12325v2),
on the activity-driven adaptive network.

Equation numbers are the source's; (1)-(3) are in the main text, (4)-(10) in the
Supplemental Material (SM).  ``dt`` matters throughout: the network is redrawn
once per step, so the source's time-averaged results hold for dt -> 0.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy import stats
from scipy.integrate import quad, solve_ivp

from unde import analytic, ensemble, simulate
from unde.engines.e4_temporal import contact_history, homophily_weights, rk4_step
from unde.substrates import ActivityDrivenGraph, activity_driven
from unde.substrates.adaptive import power_law_activities


def _paper_graph(seed: int = 1) -> ActivityDrivenGraph:
    """The source's network: N = 1000, m = 10, gamma = 2.1, epsilon = 0.01 (p. 2)."""
    return activity_driven(1000, 10, 2.1, 0.01, seed=seed)


def test_activity_distribution_matches_source() -> None:
    """Activities follow F(a) = (1-gamma)/(1-eps^(1-gamma)) a^-gamma on [eps, 1]
    (SM, 'Numerical simulations') and their mean is the closed form below
    SM Eq. (6).

    Checked three ways: a Kolmogorov-Smirnov test of 200 000 samples against the
    cumulative distribution integrated from that density (p > 0.001 required;
    the seed is fixed); the sample mean against the closed form within 4
    standard errors; the closed form against numerical integration of a F(a),
    including the cases gamma = 1 and gamma = 2 where the printed expression is 0/0.
    """
    gamma, eps = 2.1, 0.01
    a = power_law_activities(200_000, gamma, eps, np.random.default_rng(11))
    assert a.min() >= eps and a.max() <= 1.0
    norm = (1 - gamma) / (1 - eps ** (1 - gamma))

    def cdf(v: np.ndarray) -> np.ndarray:
        return norm * (v ** (1 - gamma) - eps ** (1 - gamma)) / (1 - gamma)

    assert stats.kstest(a, cdf).pvalue > 1e-3
    mean = analytic.power_law_activity_mean(gamma, eps)
    assert mean == pytest.approx(0.040852, abs=1e-6)
    assert abs(a.mean() - mean) < 4 * a.std(ddof=1) / np.sqrt(a.size)
    for g, e in ((2.1, 0.01), (1.0, 0.05), (2.0, 0.02), (0.5, 0.1), (3.5, 0.2)):
        z = quad(lambda v, g=g: v**-g, e, 1.0)[0]
        num = quad(lambda v, g=g: v ** (1 - g), e, 1.0)[0] / z
        assert analytic.power_law_activity_mean(g, e) == pytest.approx(num, rel=1e-9)


def test_time_averaged_network_matches_eq5() -> None:
    """Without homophily, how often does node i receive input from node j?

    SM Eq. (5) gives the time average <A_ij> = (m/N)(r a_i + a_j): j contacts i
    (probability a_j m/N per step) or i contacts j and the link is reciprocated
    (a_i r m/N).  Exactly, the m targets are distinct *other* nodes, so the two
    probabilities are p1 = a_j m/(N-1) and p2 = r a_i m/(N-1), and since A_ij is
    0 or 1 the probability that it is 1 is p1 + p2 - p1 p2 (the two events are
    independent).  Eq. (5) is that expression with N for N-1 and without the
    product term.

    The engine is run for 10 000 steps on 30 nodes with unequal activities
    (K = 0, so opinions play no part) and every ordered pair's count is compared
    with its binomial expectation: the largest of the 870 standardised
    deviations must be below 4.5 (chance of that failing for a correct
    implementation: about 0.6 %; the seed is fixed), their sum of squares within
    5 standard deviations of a chi-square with 870 degrees of freedom, and the
    total number of inputs within 4 standard deviations of its expectation
    (computed as if pairs were independent, which they nearly are).
    """
    n, m, r, steps = 30, 3, 0.5, 10_000
    a = np.random.default_rng(5).uniform(0.05, 0.9, n)
    g = ActivityDrivenGraph(a, m)
    res = simulate("PM-112", g, K=0.0, alpha=1.0, beta=0.0, r=r, dt=1.0, seed=2, max_time=float(steps))
    assert res.scalars["n_time_steps"] == steps and res.scalars["contacts_kept_from"] == 0.0
    ev = res.events
    count = np.zeros((n, n))
    np.add.at(count, (ev["dst"], ev["src"]), 1)  # count[i, j]: steps in which i got input from j
    p1 = a[None, :] * m / (n - 1)
    p2 = r * a[:, None] * m / (n - 1)
    p = p1 + p2 - p1 * p2
    off = ~np.eye(n, dtype=bool)
    assert np.all(count[~off] == 0)
    z = (count - steps * p)[off] / np.sqrt(steps * p * (1 - p))[off]
    assert np.abs(z).max() < 4.5
    assert abs(float(z @ z) - z.size) < 5 * np.sqrt(2 * z.size)
    total_sd = np.sqrt((steps * p * (1 - p))[off].sum())
    assert abs(count.sum() - steps * p[off].sum()) < 4 * total_sd


def test_homophily_choice_follows_eq2() -> None:
    """Eq. (2): an active agent i contacts j with probability
    |x_i - x_j|^-beta / sum_j |x_i - x_j|^-beta.

    One agent is always active, the others never.  With K = 0 all opinions
    shrink by the same factor each step, so the probabilities of Eq. (2) stay
    those of the initial opinions.  For m = 1 the 20 000 recorded contacts of a
    run are compared with Eq. (2) by a chi-square test.  For m = 2 the source
    only says 'm distinct agents chosen according to Eq. (2)'; the
    implementation draws them one after another without replacement, and the
    frequencies of the 42 ordered pairs are compared with the probabilities of
    that scheme worked out by enumeration: w1/W * w2/(W - w1).  Both tests
    require p > 0.001 (fixed seeds).
    """
    x = np.array([0.0, 0.1, -0.25, 0.4, 0.8, -0.9, 0.55, -0.05])
    beta = 1.5
    act = np.zeros(8)
    act[0] = 1.0
    g = ActivityDrivenGraph(act, 1)
    res = simulate("PM-112", g, K=0.0, alpha=1.0, beta=beta, r=0.0, initial=x, seed=3, max_time=200.0)
    ev = res.events
    assert ev["t"].size == 20_000 and np.all(ev["src"] == 0)
    w = np.abs(x[0] - x[1:]) ** -beta
    observed = np.bincount(ev["dst"], minlength=8)[1:]
    assert stats.chisquare(observed, 20_000 * w / w.sum()).pvalue > 1e-3

    g2 = ActivityDrivenGraph(act, 2)
    rng = np.random.default_rng(8)
    draws = 30_000
    seen: dict[tuple[int, int], int] = {}
    for _ in range(draws):
        _, tgt = g2.draw(rng, lambda active: homophily_weights(x, active, beta))
        key = (int(tgt[0]), int(tgt[1]))
        seen[key] = seen.get(key, 0) + 1
    pairs = list(itertools.permutations(range(1, 8), 2))
    weight = dict(zip(range(1, 8), w, strict=True))
    expect = [draws * weight[j] / w.sum() * weight[k] / (w.sum() - weight[j]) for j, k in pairs]
    assert set(seen) <= set(pairs)
    assert stats.chisquare([seen.get(pq, 0) for pq in pairs], expect).pvalue > 1e-3


def test_integration_matches_scipy_on_the_recorded_network() -> None:
    """Eq. (1) integrated independently on the network the run produced.

    The run's contacts are read back as a temporal graph.  For every time step
    the matrix A is rebuilt from the contacts stamped with that step
    (``TemporalGraph.window``) and dx_i/dt = -x_i + K sum_j A_ij tanh(alpha x_j)
    is integrated over the step with SciPy's DOP853 at tolerances near machine
    precision.  This checks the equation, the direction of the recorded contacts
    and that the engine's events are the network it actually used.

    The engine uses the source's fourth-order Runge-Kutta step of dt = 0.01, so
    it differs from the reference by its truncation error.  With K = alpha = 3
    and opinions of order 2 the measured difference after 200 steps is 3.2e-7
    (required: below 1e-6).  That this is truncation error and nothing else is
    shown by repeating the integration on the same network with two
    Runge-Kutta steps of dt/2 per network step: a fourth-order method must
    then be about 16 times closer to the reference (measured: 15.8; required:
    between 12 and 20).
    """
    g = activity_driven(60, 4, 2.1, 0.05, seed=3)
    k, alpha, dt = 3.0, 3.0, 0.01
    res = simulate("PM-112", g, K=k, alpha=alpha, beta=1.0, seed=6, max_time=2.0)
    history = contact_history(res)
    assert history.directed and history.n_contacts == res.scalars["n_contacts"]
    x = res.node["initial_opinion"].copy()
    half = x.copy()
    for step in range(200):
        t0 = step * dt
        snap = history.window(t0 - dt / 2, t0 + dt / 2)
        a = snap.to_scipy().T.tocsr()  # contact u -> v: v receives input from u, so A[v, u] = 1
        sol = solve_ivp(lambda _t, y, a=a: -y + k * (a @ np.tanh(alpha * y)), (0.0, dt), x,
                        method="DOP853", rtol=1e-13, atol=1e-15)
        assert sol.success
        x = sol.y[:, -1]
        rows, cols = a.nonzero()
        for _ in range(2):
            half = rk4_step(half, rows, cols, k, alpha, dt / 2)
    assert np.abs(x).max() > 1.0  # the run left the initial interval: the coupling was at work
    err = float(np.max(np.abs(x - res.node["final_opinion"])))
    err_half = float(np.max(np.abs(x - half)))
    assert err < 1e-6
    assert 12.0 < err / err_half < 20.0


def _rate(graph: ActivityDrivenGraph, alpha: float, dt: float, n_runs: int, t0: float, t1: float,
          seed: int) -> tuple[float, float]:
    """Mean and standard error over runs of the growth rate of the mean opinion
    between t0 and t1, starting from equal small opinions (no homophily, K = 1)."""
    start = [1e-6] * graph.n_nodes
    rates = []
    for k in range(n_runs):
        r = simulate("PM-112", graph, K=1.0, alpha=alpha, beta=0.0, dt=dt, seed=seed, realisation=k,
                     max_time=t1, initial={"mode": "values", "values": start})
        mean = r.series["mean opinion"]
        i0 = int(np.argmin(np.abs(r.t - t0)))
        assert np.abs(r.node["final_opinion"]).max() < 1e-2  # still in the linear regime
        rates.append(np.log(mean[-1] / mean[i0]) / (r.t[-1] - r.t[i0]))
    arr = np.asarray(rates)
    return float(arr.mean()), float(arr.std(ddof=1) / np.sqrt(arr.size))


@pytest.mark.parametrize("alpha", [1.0, 2.0])
def test_consensus_threshold_with_equal_activities_matches_eq3(alpha: float) -> None:
    """Eq. (3): the neutral consensus loses stability at alpha_c = 1/((1+r) K m <a>);
    SM Eq. (9) gives the growth rate of small opinions, K alpha m (1+r) <a> - 1
    (times (N-1)/N as printed).

    The derivation assumes a network much faster than the opinions and equal
    activities.  Here all activities are 0.1 (N = 400, m = 5, r = 0.5, K = 1,
    so alpha_c = 4/3) and the growth rate of the mean opinion over 4 time units
    is measured from 16 runs each at dt = 0.01 and dt = 0.0025, below
    (alpha = 1) and above (alpha = 2) the threshold.  At finite dt the rate
    exceeds the formula by an amount proportional to dt (an agent that is
    active gives and receives several inputs in the same step; measured excess
    at dt = 0.01: 0.007 for alpha = 1 and 0.027 for alpha = 2), so the two step
    sizes are extrapolated linearly to dt = 0.  That value must equal
    K alpha m (1+r) a - 1 = -0.25 or +0.5 within 4 standard errors; measured:
    -0.2510 +- 0.0011 and 0.5022 +- 0.0019.  (The term of order dt^2 left by the
    extrapolation is below 0.001, estimated from a run with 32 realisations.)
    The rate must also have the sign Eq. (3) predicts at both step sizes.

    The factor (N-1)/N of SM Eq. (9) (0.9975 here) is not resolved by this test;
    it stems from the source's m/N where the simulation, choosing among the
    N-1 other agents, has m/(N-1) (see test_time_averaged_network_matches_eq5).
    """
    n, a, m, r = 400, 0.1, 5, 0.5
    g = ActivityDrivenGraph(np.full(n, a), m)
    assert analytic.radicalization_alpha_c(1.0, m, r, a) == pytest.approx(4 / 3)
    predicted = analytic.radicalization_mean_field_rate(1.0, alpha, m, r, a)
    assert predicted == pytest.approx(0.75 * alpha - 1.0)
    assert analytic.radicalization_rate_from_activities(1.0, alpha, m, r, g.activity) == pytest.approx(predicted)
    # separate seeds for the two values of alpha: without homophily the contacts do not depend
    # on alpha, so equal seeds would give the two cases the same networks and the same noise
    coarse, se_coarse = _rate(g, alpha, 0.01, 16, 0.0, 4.0, seed=30 + int(alpha))
    fine, se_fine = _rate(g, alpha, 0.0025, 16, 0.0, 4.0, seed=40 + int(alpha))
    limit = (4 * fine - coarse) / 3
    se = float(np.hypot(4 * se_fine, se_coarse) / 3)
    assert se < 0.003
    assert abs(limit - predicted) < 4 * se
    assert np.sign(coarse) == np.sign(fine) == np.sign(predicted)


def test_consensus_threshold_with_power_law_activities() -> None:
    """With the source's power-law activities Eq. (3) is NOT reproduced as the
    stability threshold, and this test does not assert it.

    Eq. (3) follows from SM Eq. (5) by replacing every activity with the mean
    (SM Eq. 6).  Keeping each node's activity, the time-averaged matrix
    (m/(N-1))(r a_i + a_j) has a larger leading eigenvalue than m (1+r) <a>
    whenever activities differ, because active agents both send and receive
    more.  For the source's network (N = 1000, m = 10, gamma = 2.1, eps = 0.01,
    r = 0.5) and K = 1, Eq. (3) gives alpha_c = 1.60 (with this sample's mean
    activity) while the eigenvalue gives 1.05.

    At alpha = 1.3, between the two, small opinions are measured to grow.  The
    rate from 6 runs each at dt = 0.01 and 0.005 (mean opinion between t = 5
    and t = 10, after the other modes have decayed), extrapolated linearly to
    dt = 0, must equal the eigenvalue prediction
    (``analytic.radicalization_rate_from_activities``, our own step from SM
    Eq. 5) within 4 standard errors (predicted 0.235; measured 0.236 +- 0.006),
    and must be positive by more than 4 standard errors, where SM Eq. (9)
    predicts decay at rate -0.19.
    """
    g = _paper_graph()
    k, m, r, alpha = 1.0, g.m, 0.5, 1.3
    ac_paper = analytic.radicalization_alpha_c(k, m, r, float(g.activity.mean()))
    eig = analytic.radicalization_rate_from_activities(k, 1.0, m, r, g.activity) + 1.0
    assert ac_paper == pytest.approx(1.60, abs=0.01) and 1.0 / eig == pytest.approx(1.05, abs=0.01)
    assert 1.0 / eig < alpha < ac_paper
    assert analytic.radicalization_mean_field_rate(k, alpha, m, r, float(g.activity.mean())) < -0.15
    predicted = analytic.radicalization_rate_from_activities(k, alpha, m, r, g.activity)
    coarse, se_coarse = _rate(g, alpha, 0.01, 6, 5.0, 10.0, seed=5)
    fine, se_fine = _rate(g, alpha, 0.005, 6, 5.0, 10.0, seed=6)
    limit = 2 * fine - coarse
    se = float(np.hypot(2 * se_fine, se_coarse))
    assert se < 0.015
    assert abs(limit - predicted) < 4 * se
    assert limit > 4 * se and fine > 4 * se_fine and coarse > 4 * se_coarse


def test_figure_1_regimes() -> None:
    """The three regimes of Fig. 1 at the source's settings (N = 1000, m = 10,
    gamma = 2.1, eps = 0.01, K = 3, r = 0.5, opinions initially evenly spaced on
    [-1, 1], run to t = 10 as in the figure), three seeds each.  Only what the
    text and caption state is asserted:

    (a) alpha = 0.05, beta = 2: 'all opinions converge to zero'.  The largest
        |x| at t = 10 must be below 0.01 (measured: about 0.002; initial: 1).
    (b) alpha = 3, beta = 0: 'all opinions will be directly absorbed by one of
        the two sides', reaching 'values far outside of the initial opinion
        interval'.  Every agent must have the same sign and some |x| > 1.
    (c) alpha = 3, beta = 3: opinions 'split into two opposite sides'.  Both
        signs must be held by at least a third of the agents (measured shares
        are within a few per cent of one half) and some |x| > 1 on each side.

    The source says both outcomes of (b) are equally likely; three runs cannot
    test that and it is not asserted.
    """
    g = _paper_graph()
    for seed in range(3):
        a = simulate("PM-112", g, K=3.0, alpha=0.05, beta=2.0, seed=seed, max_time=10.0)
        assert np.abs(a.node["final_opinion"]).max() < 0.01
        b = simulate("PM-112", g, K=3.0, alpha=3.0, beta=0.0, seed=seed, max_time=10.0)
        xb = b.node["final_opinion"]
        assert (np.all(xb > 0) or np.all(xb < 0)) and np.abs(xb).max() > 1.0
        c = simulate("PM-112", g, K=3.0, alpha=3.0, beta=3.0, seed=seed, max_time=10.0)
        xc = c.node["final_opinion"]
        assert c.scalars["final_positive_share"] > 1 / 3 and c.scalars["final_negative_share"] > 1 / 3
        assert xc.max() > 1.0 and xc.min() < -1.0


def test_polarised_state_is_an_echo_chamber() -> None:
    """In the polarised state agents are in contact with the like-minded
    (Fig. 4(a) and its discussion: a user's opinion and the average opinion of
    their neighbours in the aggregated interaction network are similar).

    The contacts of the last 45 time steps of a polarised run (the source
    aggregates 45 snapshots; K = 2.5, alpha = 4.5, beta = 2, r = 0.65 as in
    Fig. 4(a), run to t = 10) are aggregated with ``TemporalGraph.window`` and
    each agent's opinion is compared with the mean opinion of the agents it
    exchanged input with.  The source gives no number, so the comparison is
    with chance: the same two statistics after shuffling the opinions among the
    agents, 1000 times.  Measured: neighbours' mean on the agent's own side for
    87 % of agents (shuffled: 50 % +- 2 %, largest 55 %); correlation between
    own opinion and neighbours' mean 0.77 (shuffled: 0.00 +- 0.04, largest
    0.12).  Required: both above every one of the 1000 shuffles, by at least 10
    of their standard deviations.  The same run without homophily (beta = 0)
    must not be split at all.
    """
    g = _paper_graph()
    res = simulate("PM-112", g, K=2.5, alpha=4.5, beta=2.0, r=0.65, seed=1, max_time=10.0)
    x = res.node["final_opinion"]
    assert min(res.scalars["final_positive_share"], res.scalars["final_negative_share"]) > 1 / 3
    snap = contact_history(res).window(10.0 - 45.5 * 0.01, np.inf)
    adj = snap.to_scipy()
    adj = ((adj + adj.T) > 0).astype(float)
    degree = np.asarray(adj.sum(axis=1)).ravel()
    has = degree > 0
    assert has.sum() > 500

    def measures(y: np.ndarray) -> tuple[float, float]:
        neighbour_mean = (adj @ y)[has] / degree[has]
        return (float(np.mean(np.sign(neighbour_mean) == np.sign(y[has]))),
                float(np.corrcoef(y[has], neighbour_mean)[0, 1]))

    rng = np.random.default_rng(0)
    null = np.asarray([measures(rng.permutation(x)) for _ in range(1000)])
    for observed, column in zip(measures(x), null.T, strict=True):
        assert observed > column.max()
        assert observed > column.mean() + 10 * column.std()
    flat = simulate("PM-112", g, K=2.5, alpha=4.5, beta=0.0, r=0.65, seed=1, max_time=10.0)
    assert max(flat.scalars["final_positive_share"], flat.scalars["final_negative_share"]) == 1.0


def test_ensemble_of_one_sided_outcomes_is_reproducible() -> None:
    """Ensembles use the same streams as single runs: member k of an ensemble
    equals ``simulate(..., realisation=k)`` exactly, on the source's network."""
    g = _paper_graph()
    e = ensemble("PM-112", g, K=3.0, alpha=3.0, beta=0.0, n=4, seed=9, max_time=3.0)
    one = simulate("PM-112", g, K=3.0, alpha=3.0, beta=0.0, seed=9, realisation=2, max_time=3.0)
    assert e.scalars["final_mean_opinion"][2] == one.scalars["final_mean_opinion"]
    assert e.scalars["n_contacts"][2] == one.scalars["n_contacts"]
