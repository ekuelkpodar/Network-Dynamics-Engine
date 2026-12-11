"""Verification of engine E5 with HawkesN (Rizoiu et al. 2018)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import kstest

from unde import analytic, ensemble, simulate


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
