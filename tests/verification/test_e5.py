"""Verification of engine E5 with HawkesN (Rizoiu et al. 2018) and the Hawkes
process (Laub, Taimre, Pollett, arXiv:1507.02822; equation numbers below are
that paper's)."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.stats import ks_2samp, kstest

from unde import analytic, ensemble, simulate
from unde.substrates import path
from unde.substrates.static import StaticGraph


def test_hawkesn_time_rescaling() -> None:
    """Time-rescaling theorem: for a point process with intensity lambda(t), the
    integrals of lambda between consecutive events are independent Exp(1).

    The integrals are computed here from the event times and the paper's Eqs. (7)
    and (8) alone: between events i-1 and i (N_t = i events so far, kernel sum A
    just after event i-1) the integral is (1 - i/N)[mu d + A (1 - e^{-theta d}) / theta]."""
    mu, kappa, theta, n_pop = 0.3, 0.9, 1.5, 400
    incs = []
    for k in range(40):
        r = simulate("PM-146", mu=mu, kappa=kappa, theta=theta, population=n_pop, seed_events=0,
                     seed=5, realisation=k, max_time=60.0)
        t = r.events["t"]
        a, last = 0.0, 0.0
        for i, ti in enumerate(t):
            d = ti - last
            incs.append((1 - i / n_pop) * (mu * d + a * (1 - np.exp(-theta * d)) / theta))
            a = a * np.exp(-theta * d) + kappa * theta
            last = ti
    incs_arr = np.asarray(incs)
    assert incs_arr.size > 2000
    assert kstest(incs_arr, "expon").pvalue > 0.01
    assert incs_arr.mean() == pytest.approx(1.0, abs=4 / np.sqrt(incs_arr.size))
    # successive integrals are uncorrelated
    c = np.corrcoef(incs_arr[:-1], incs_arr[1:])[0, 1]
    assert abs(c) < 4 / np.sqrt(incs_arr.size)


def test_hawkesn_pure_birth_mean() -> None:
    """With kappa = 0 and no seed events the intensity is mu (1 - N_t/N): a pure
    birth process with E[N_t] = N (1 - e^{-mu t / N}).  'When t = 0, lambda = mu;
    when N_t = N, lambda = 0' (Sec. 3.1)."""
    mu, n_pop, n = 2.0, 50, 4000
    for t_end in (10.0, 40.0):
        e = ensemble("PM-146", mu=mu, kappa=0.0, theta=1.0, population=n_pop, seed_events=0,
                     n=n, seed=1, max_time=t_end)
        x = e.scalars["n_events"]
        want = float(analytic.hawkesn_pure_birth_mean(mu, n_pop, t_end))
        assert x.mean() == pytest.approx(want, abs=4 * x.std() / np.sqrt(n))
        assert x.max() <= n_pop
    e = ensemble("PM-146", mu=mu, kappa=0.0, theta=1.0, population=n_pop, seed_events=0, n=50, seed=2)
    assert np.all(e.scalars["n_events"] == n_pop) and np.all(e.stop_reasons == "absorbed")


def test_hawkesn_large_population_branching() -> None:
    """Appendix I, Eq. (42): for large N an event directly triggers kappa further
    events on average.  With mu = 0, one seed and kappa < 1 the cascade is then a
    subcritical branching process whose mean total size is 1 / (1 - kappa) and
    whose chance of no offspring at all is e^{-kappa} (Poisson offspring)."""
    n = 20_000
    for kappa in (0.3, 0.7):
        e = ensemble("PM-146", mu=0.0, kappa=kappa, theta=0.5, population=10**9, n=n, seed=3)
        x = e.scalars["n_events"]
        assert np.all(e.stop_reasons == "absorbed")
        assert x.mean() == pytest.approx(1 / (1 - kappa), abs=4 * x.std() / np.sqrt(n))
        p0 = np.exp(-kappa)
        assert np.mean(x == 1) == pytest.approx(p0, abs=4 * np.sqrt(p0 * (1 - p0) / n))


def test_hawkesn_matches_discretised_simulation() -> None:
    """An independent simulation in small time steps (an event occurs in a step
    with probability intensity * dt, with the intensity of Eqs. 7-8 evaluated at
    the start of the step) gives the same distribution of N_T, at the paper's
    synthetic parameters kappa = 5, theta = 0.2, N = 100 (Sec. 5.2)."""
    kappa, theta, n_pop, t_end = 5.0, 0.2, 100, 4.0
    reps, dt = 6000, 1e-3
    rng = np.random.default_rng(0)
    count = np.ones(reps)
    a = np.full(reps, kappa * theta)
    decay = np.exp(-theta * dt)
    for _ in range(round(t_end / dt)):
        lam = (1 - count / n_pop) * a
        fire = rng.random(reps) < lam * dt
        a = a * decay + fire * kappa * theta
        count += fire
    e = ensemble("PM-146", n=reps, seed=8, max_time=t_end)
    x = e.scalars["n_events"].astype(float)
    assert np.all(e.stop_reasons != "step-limit")
    se = np.sqrt(x.var() / reps + count.var() / reps)
    assert abs(x.mean() - count.mean()) < 4 * se + 0.05  # 0.05: allowance for the O(dt) bias
    for qtl in (0.1, 0.5, 0.9):
        assert abs(np.quantile(x, qtl) - np.quantile(count, qtl)) <= 2
    # at these parameters most cascades take over the population
    full = ensemble("PM-146", n=2000, seed=9)
    assert np.mean(full.scalars["n_events"] > 90) > 0.5


# --------------------------------------------------------------- Hawkes
def _exp1_checks(incs: NDArray[np.float64]) -> None:
    """Independent Exp(1) increments: distribution (Kolmogorov-Smirnov at the 1 %
    level), mean 1 within 4 standard errors (an Exp(1) variable has standard
    deviation 1), and lag-1 correlation 0 within 4 standard errors (1/sqrt(n))."""
    assert kstest(incs, "expon").pvalue > 0.01
    assert incs.mean() == pytest.approx(1.0, abs=4 / np.sqrt(incs.size))
    assert abs(np.corrcoef(incs[:-1], incs[1:])[0, 1]) < 4 / np.sqrt(incs.size)


def _compensator(t: NDArray[np.float64], lam: float, alpha: float, beta: float) -> NDArray[np.float64]:
    """Eq. (18) at every event time: lam t_k - (alpha/beta) sum_{i<=k} [exp(-beta (t_k - t_i)) - 1]."""
    out = np.empty(t.size)
    for k in range(t.size):
        out[k] = lam * t[k] - alpha / beta * np.sum(np.exp(-beta * (t[k] - t[: k + 1])) - 1.0)
    return out


def _thinning(rng: np.random.Generator, t_end: float, lam: NDArray[np.float64],
              jump: NDArray[np.float64], beta: float) -> NDArray[np.int64]:
    """Events per stream on [0, t_end] by Ogata's thinning (Algorithm 2), written
    for several streams: jump[i, j] is the rise of stream i's intensity at an
    event of stream j (Eq. 13 with one decay rate).  The bound M is the total
    intensity just after the last candidate, which no later intensity exceeds
    until the next event.  A kept candidate goes to stream i with probability
    intensity_i / total.  For one stream this is Algorithm 2 as printed."""
    m = lam.size
    t, excite, counts = 0.0, np.zeros(m), np.zeros(m, np.int64)
    while True:
        bound = lam.sum() + excite.sum()
        step = rng.exponential(1.0 / bound)
        t += step
        if t >= t_end:
            return counts
        excite = excite * np.exp(-beta * step)
        rates = lam + excite
        u = rng.uniform(0.0, bound)
        if u <= rates.sum():
            j = int(np.searchsorted(np.cumsum(rates), u, side="right"))
            j = min(j, m - 1)
            counts[j] += 1
            excite = excite + jump[:, j]


@pytest.mark.parametrize(("lam", "alpha", "beta"), [(1.0, 2.0, 8.0), (1.0, 1.0, 1.1), (0.5, 0.0, 1.0)])
def test_hawkes_mean_and_variance_of_counts(lam: float, alpha: float, beta: float) -> None:
    """Counts of one stream against the source's first and second moments.

    (a) Started empty at time 0, the mean intensity g(t) solves the renewal
    equation of Sec. 3.3 and tends to lam / (1 - n) (Eq. 6).  For exponential
    excitation that equation has the closed solution in
    ``analytic.hawkes_mean_count`` (our integration of the source's equations);
    the ensemble mean of N(T) must equal it within 4 standard errors.
    (b) One long run: events per unit time equal lam / (1 - n) (Eq. 7), within
    4 standard deviations of N(0, t] as given by Theorem 1, sqrt(lam t / (1-n)^3).
    The start-up deficit, (lam* - lam) / (beta - alpha) events in total, is added
    to the allowance.
    (c) In the stationary regime (after a burn-in of 10 relaxation times
    1 / (beta - alpha), which leaves a relative offset of e^-10 in the rate) the
    variance of the count in a window follows from the covariance density of
    Theorem 2 (``analytic.hawkes_count_variance``); the sample variance must
    agree within 4 of its standard errors (from the sample fourth moment).

    Parameter sets: Fig. 11 (self-excitation values), Fig. 9, and alpha = 0, the
    Poisson process."""
    n_ratio = analytic.hawkes_branching_ratio(alpha, beta)
    gap = beta - alpha
    # (a)
    t_end, reps = 40.0, 1500
    e = ensemble("PM-094", lam=lam, alpha=alpha, beta=beta, n=reps, seed=21, max_time=t_end)
    x = e.scalars["n_events"].astype(float)
    assert np.all(e.stop_reasons == "time-limit")
    want = float(analytic.hawkes_mean_count(lam, alpha, beta, t_end))
    assert x.mean() == pytest.approx(want, abs=4 * x.std(ddof=1) / np.sqrt(reps))
    # (b)
    t_long = 20_000.0
    r = simulate("PM-094", lam=lam, alpha=alpha, beta=beta, seed=22, max_time=t_long)
    rate = analytic.hawkes_stationary_rate(lam, alpha, beta)
    sd = np.sqrt(lam * t_long / (1 - n_ratio) ** 3)
    assert abs(r.scalars["n_events"] - rate * t_long) < 4 * sd + (rate - lam) / gap
    assert r.scalars["mean_rate"] == pytest.approx(r.scalars["n_events"] / t_long)
    # (c)
    burn, window, reps = 10.0 / gap, max(5.0 / gap, 20.0), 800
    counts = np.empty(reps)
    for k in range(reps):
        t = simulate("PM-094", lam=lam, alpha=alpha, beta=beta, seed=23, realisation=k,
                     max_time=burn + window).events["t"]
        counts[k] = np.count_nonzero(t > burn)
    var_want = analytic.hawkes_count_variance(lam, alpha, beta, window)
    dev = (counts - counts.mean()) ** 2
    assert dev.mean() == pytest.approx(var_want, abs=4 * dev.std(ddof=1) / np.sqrt(reps))
    assert counts.mean() == pytest.approx(rate * window, abs=4 * np.sqrt(var_want / reps))
    # the window variance per unit time approaches Theorem 1's lam / (1 - n)^3
    big = 1e7 / gap
    assert analytic.hawkes_count_variance(lam, alpha, beta, big) / big == pytest.approx(
        lam / (1 - n_ratio) ** 3, rel=1e-6)


def test_hawkes_time_rescaling() -> None:
    """Random time change theorem (Theorem 4): the compensator values at the
    event times form a unit-rate Poisson process, so their successive differences
    are independent Exp(1).  The compensator is computed here from the event
    times alone with the source's closed form, Eq. (18), by direct summation.
    Parameters (lam, alpha, beta) = (0.5, 2, 2.1) and the horizon 120 are those of
    the source's own demonstration, Fig. 6."""
    lam, alpha, beta = 0.5, 2.0, 2.1
    incs = []
    for k in range(4):
        t = simulate("PM-094", lam=lam, alpha=alpha, beta=beta, seed=31, realisation=k,
                     max_time=120.0).events["t"]
        incs.append(np.diff(_compensator(t, lam, alpha, beta), prepend=0.0))
    all_incs = np.concatenate(incs)
    assert all_incs.size > 1500
    _exp1_checks(all_incs)


def test_hawkes_background_fraction() -> None:
    """Immigration-birth representation (Sec. 3.3): immigrants arrive as a Poisson
    process of rate lam, every other event is a descendant, and an event is a
    descendant with probability n = alpha / beta.

    The run labels each event as coming from the background rate or not.  Checked
    over an ensemble: the number of background events has mean and variance
    lam T (Poisson); the mean number of triggered events is E[N(T)] - lam T with
    E[N(T)] from ``analytic.hawkes_mean_count``.  All within 4 standard errors.
    Over one long run the triggered share equals n within the 4-sigma band that
    Theorem 1 gives for the total count (a deviation dN of the total, at a fixed
    number of immigrants, moves the share by (1 - n) dN / N)."""
    lam, alpha, beta, t_end, reps = 1.5, 1.2, 2.0, 30.0, 3000
    n_ratio = alpha / beta
    e = ensemble("PM-094", lam=lam, alpha=alpha, beta=beta, n=reps, seed=41, max_time=t_end)
    b, d = e.scalars["n_background"].astype(float), e.scalars["n_triggered"].astype(float)
    assert np.array_equal(b + d, e.scalars["n_events"])
    assert b.mean() == pytest.approx(lam * t_end, abs=4 * np.sqrt(lam * t_end / reps))
    dev = (b - b.mean()) ** 2
    assert dev.mean() == pytest.approx(lam * t_end, abs=4 * dev.std(ddof=1) / np.sqrt(reps))
    want = float(analytic.hawkes_mean_count(lam, alpha, beta, t_end)) - lam * t_end
    assert d.mean() == pytest.approx(want, abs=4 * d.std(ddof=1) / np.sqrt(reps))
    t_long = 30_000.0
    s = simulate("PM-094", lam=lam, alpha=alpha, beta=beta, seed=42, max_time=t_long).scalars
    n_total = lam * t_long / (1 - n_ratio)
    band = 4 * np.sqrt(lam * t_long / (1 - n_ratio) ** 3) * (1 - n_ratio) / n_total
    band += 4 * np.sqrt(lam * t_long) / n_total  # Poisson spread of the immigrants
    assert s["n_triggered"] / s["n_events"] == pytest.approx(n_ratio, abs=band)
    assert band < 0.02


def test_hawkes_matches_thinning() -> None:
    """The exact event-by-event sampler against an independent implementation of
    the source's Algorithm 2 (Ogata's modified thinning), for one stream at the
    parameters of Fig. 9, (lam, alpha, beta) = (1, 1, 1.1), and for three streams
    on a weighted path with unequal background rates.

    The distribution of the number of events by time T must agree: means within
    4 standard errors of the difference, and a two-sample Kolmogorov-Smirnov
    test at the 1 % level (one stream); per-node means within 4 standard errors
    (three streams)."""
    reps, t_end = 3000, 15.0
    rng = np.random.default_rng(5)
    ref = np.array([_thinning(rng, t_end, np.array([1.0]), np.array([[1.0]]), 1.1)[0]
                    for _ in range(reps)], float)
    x = ensemble("PM-094", lam=1.0, alpha=1.0, beta=1.1, n=reps, seed=51,
                 max_time=t_end).scalars["n_events"].astype(float)
    se = np.sqrt(x.var(ddof=1) / reps + ref.var(ddof=1) / reps)
    assert abs(x.mean() - ref.mean()) < 4 * se
    assert ks_2samp(x, ref).pvalue > 0.01
    # three streams: 0 -(weight 2)- 1 -(weight 0.5)- 2
    g = StaticGraph.from_edges(3, [0, 1], [1, 2], [2.0, 0.5])
    lam = np.array([0.4, 1.0, 2.0])
    alpha, cross, beta, t_end, reps = 0.8, 0.6, 3.0, 10.0, 800
    jump = alpha * np.eye(3) + cross * g.to_scipy().toarray()
    ref3 = np.array([_thinning(rng, t_end, lam, jump, beta) for _ in range(reps)], float)
    got = np.array([simulate("PM-094", g, lam=lam, alpha=alpha, alpha_cross=cross, beta=beta, seed=52,
                             realisation=k, max_time=t_end).node["events"] for k in range(reps)], float)
    se3 = np.sqrt(got.var(axis=0, ddof=1) / reps + ref3.var(axis=0, ddof=1) / reps)
    assert np.all(np.abs(got.mean(axis=0) - ref3.mean(axis=0)) < 4 * se3)
    # and both agree with the mean counts from the linear equations for the mean intensities
    want = analytic.hawkes_network_mean_counts(g, lam, alpha, cross, beta, t_end)
    assert np.all(np.abs(got.mean(axis=0) - want) < 4 * got.std(axis=0, ddof=1) / np.sqrt(reps))


def test_hawkes_pair_pools_to_one_stream() -> None:
    """Two mutually exciting streams at the parameters of Fig. 11: lam_1 = lam_2 = 1,
    all alpha_{i,j} = 2, all beta_{i,j} = 8 (two linked nodes, alpha = alpha_cross = 2).

    By Eq. (13) every event raises both intensities by 2, so the two intensities
    are equal at all times (the source notes this under Fig. 11) and their sum is
    2 + sum_j 4 exp(-8 (t - t_j)): the pooled events form one Hawkes process with
    (lam, alpha, beta) = (2, 4, 8).  Checked with one-stream results only:
    * the pooled event times pass the time-rescaling test with the compensator
      of Eq. (18) for (2, 4, 8);
    * the ensemble mean of the total count equals ``hawkes_mean_count(2, 4, 8, T)``
      within 4 standard errors (long-run rate 2 / (1 - 1/2) = 4, Eq. 7);
    * each event falls on either node with probability 1/2 independently, so the
      count of node 0 given the total N is Binomial(N, 1/2): within 4 sqrt(N)/2."""
    g = path(2)
    kw = {"lam": 1.0, "alpha": 2.0, "alpha_cross": 2.0, "beta": 8.0}
    r = simulate("PM-094", g, kw, seed=61, max_time=500.0)
    t = r.events["t"]
    assert t.size > 1500 and np.array_equal(np.bincount(r.events["node"], minlength=2), r.node["events"])
    _exp1_checks(np.diff(_compensator(t, 2.0, 4.0, 8.0), prepend=0.0))
    n0, n_all = int(r.node["events"][0]), int(r.scalars["n_events"])
    assert abs(n0 - n_all / 2) < 4 * np.sqrt(n_all) / 2
    reps, t_end = 2000, 20.0
    x = ensemble("PM-094", g, kw, n=reps, seed=62, max_time=t_end).scalars["n_events"].astype(float)
    want = float(analytic.hawkes_mean_count(2.0, 4.0, 8.0, t_end))
    assert x.mean() == pytest.approx(want, abs=4 * x.std(ddof=1) / np.sqrt(reps))
    assert analytic.hawkes_network_branching_ratio(g, 2.0, 2.0, 8.0) == pytest.approx(0.5)


def test_hawkes_network_time_rescaling_and_rates() -> None:
    """Many streams on a network with unequal degrees (a star joined to a ring,
    12 nodes) and a different background rate at every node.

    Time rescaling (Theorem 4) applied to each stream: the integral of stream
    i's intensity, Eq. (13) with alpha_{i,i} = alpha, alpha_{i,j} = alpha_cross on
    edges and one beta, between its own consecutive events is Exp(1).  The
    integrals are computed here from the recorded event times and nodes alone.
    The source states the theorem for one process; applying it to each stream
    of a mutually exciting family, with that stream's own intensity, is the
    standard extension and is our step.

    Long-run rates: events per node per unit time against (I - G)^-1 lam with
    G = (alpha I + alpha_cross A) / beta.  For one stream this is Eq. (7); the
    matrix form is our extension (``analytic.hawkes_network_mean_counts``).
    Tolerance: 4 standard errors over independent runs."""
    n = 12
    src = [0, 0, 0, 0, 0, *range(5, 11), 11]
    dst = [1, 2, 3, 4, 5, *range(6, 12), 5]
    g = StaticGraph.from_edges(n, src, dst)
    lam = np.linspace(0.2, 1.3, n)
    alpha, cross, beta, t_end = 1.0, 0.7, 4.0, 150.0
    adj = g.to_scipy().toarray()
    assert 0.5 < analytic.hawkes_network_branching_ratio(g, alpha, cross, beta) < 1.0
    r = simulate("PM-094", g, lam=lam, alpha=alpha, alpha_cross=cross, beta=beta, seed=71, max_time=t_end)
    t, who = r.events["t"], r.events["node"]
    jump = alpha * np.eye(n) + cross * adj
    excite, last, since = np.zeros(n), 0.0, np.zeros(n)
    incs = []
    for tk, j in zip(t, who, strict=True):
        d = tk - last
        since += lam * d + excite * (1.0 - np.exp(-beta * d)) / beta
        excite = excite * np.exp(-beta * d) + jump[:, j]
        incs.append(since[j])
        since[j] = 0.0
        last = tk
    _exp1_checks(np.asarray(incs))
    assert len(incs) > 2000
    reps = 300
    got = np.array([simulate("PM-094", g, lam=lam, alpha=alpha, alpha_cross=cross, beta=beta, seed=72,
                             realisation=k, max_time=60.0).node["events"] for k in range(reps)], float)
    want = analytic.hawkes_network_mean_counts(g, lam, alpha, cross, beta, 60.0)
    assert np.all(np.abs(got.mean(axis=0) - want) < 4 * got.std(axis=0, ddof=1) / np.sqrt(reps))
    stationary = np.linalg.solve(np.eye(n) - jump / beta, lam)
    assert np.allclose(want / 60.0, stationary, rtol=0.05)  # the start-up deficit is small at T = 60
