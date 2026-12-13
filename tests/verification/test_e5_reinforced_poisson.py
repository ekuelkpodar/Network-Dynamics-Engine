"""Verification of PM-143 Reinforced Poisson process (ageing-attachment rule
of engine E5 with the forecast of its source).

Source: Shen, Wang, Song, Barabási, 'Modeling and predicting popularity
dynamics via reinforced Poisson processes', AAAI 2014 (the published PDF;
equation numbers are the published ones).  An item gains attention at the
rate lambda f(t) (m + i) after i events (Eqs. 1, 2), f being the log-normal
density (Eq. 16).  From the events up to T the source estimates lambda
(Eq. 6) and predicts the count at t > T, without a prior (Eq. 8) and with a
gamma prior on lambda (Eqs. 9-11).

Checks: numbers printed in the source (Table 3), the printed gradients
against numerical derivatives of the printed likelihoods, the exact
distribution of the simulated counts, and the statistical properties that
make Eqs. 6, 8 and 11 what the source says they are (maximum-likelihood
estimate, conditional mean, posterior mean), tested on simulated histories.
"""

from __future__ import annotations

from math import exp, log, sqrt
from typing import Any

import numpy as np
from scipy import stats
from scipy.special import ndtr

from unde import analytic, models, simulate
from unde.engines import engine_for
from unde.engines.stepped import SteppedState
from unde.run.config import InitSpec, StopSpec
from unde.substrates.wellmixed import NoGraph

MODEL = "PM-143"
MU, SIGMA, M, T, LATER = 1.479, 1.2, 30.0, 10.0, 30.0  # the defaults


def _run(params: dict[str, Any], seed: int, stops: tuple[float | None, ...] = (None,)) -> SteppedState:
    """One realisation, advanced through the time limits in turn."""
    spec = models.get(MODEL)
    engine = engine_for(spec.engine, spec.rule)
    state = engine.initialise(engine.compile(spec, NoGraph(), spec.resolve_params(params)), InitSpec(), seed)
    for limit in stops:
        engine.advance(state, StopSpec(max_time=limit))
    return state


def _history(state: SteppedState, until: float) -> np.ndarray[Any, np.dtype[np.float64]]:
    times = np.asarray(state.data["times"], np.float64)
    return times[times <= until]


def test_printed_prior_means_are_shape_over_rate() -> None:
    """Table 3 prints alpha, beta and alpha / beta for four decades; the ratio
    of the printed alpha and beta is the printed mean in every row, which
    fixes beta as the rate of the gamma prior of Eq. 9.  The defaults are the
    row of the 1960s, and m = 30 the value of the experiments."""
    for alpha, beta, mean in ((4.237, 4.061, 1.043), (4.759, 4.440, 1.072), (6.130, 4.924, 1.245),
                              (10.706, 5.379, 1.990)):
        assert round(alpha / beta, 3) == mean
        assert abs(stats.gamma(alpha, scale=1.0 / beta).mean() - alpha / beta) < 1e-12
    spec = models.get(MODEL)
    assert (spec.param("prior_shape").default, spec.param("prior_rate").default) == (4.759, 4.440)
    assert spec.param("fitness").default == 1.072 and spec.param("m").default == 30.0
    assert spec.param("observe_at").default == 10.0 and spec.param("predict_at").default == 30.0


def test_gradients_of_eqs_17_18_13_14_match_numerical_derivatives() -> None:
    """The printed gradients are the derivatives of the printed likelihoods:
    Eqs. 17, 18 of the logarithm of Eq. 5 in mu and sigma, and Eqs. 13, 14 of
    Eq. 12 in beta and alpha (central differences)."""
    rng = np.random.default_rng(5)
    times = np.sort(rng.lognormal(1.0, 0.8, 25))
    horizon = float(times[-1]) * 1.3
    lam, mu, sigma, m, h = 0.9, 1.2, 0.7, 12.0, 1e-6

    def value(a: float, b: float) -> float:
        return analytic.rpp_log_likelihood(times, horizon, lam, a, b, m)

    d_mu, d_sigma = analytic.rpp_log_likelihood_gradient(times, horizon, lam, mu, sigma, m)
    assert abs(d_mu - (value(mu + h, sigma) - value(mu - h, sigma)) / (2 * h)) < 1e-5 * max(1.0, abs(d_mu))
    assert abs(d_sigma - (value(mu, sigma + h) - value(mu, sigma - h)) / (2 * h)) < 1e-5 * max(1.0, abs(d_sigma))
    # Eq. 6 is where the derivative of Eq. 5 in lambda vanishes
    best = analytic.rpp_fitness_estimate(times, horizon, mu, sigma, m)
    slope = (analytic.rpp_log_likelihood(times, horizon, best + h, mu, sigma, m)
             - analytic.rpp_log_likelihood(times, horizon, best - h, mu, sigma, m)) / (2 * h)
    assert abs(slope) < 1e-5 and best == times.size / analytic.rpp_exposure(times, horizon, mu, sigma, m)

    counts = rng.poisson(20.0, 40)
    exposures = rng.uniform(5.0, 30.0, 40)
    alpha, beta = 3.3, 2.1

    def prior(a: float, b: float) -> float:
        return analytic.rpp_prior_log_likelihood(counts, exposures, a, b)

    d_alpha, d_beta = analytic.rpp_prior_gradient(counts, exposures, alpha, beta)
    assert abs(d_alpha - (prior(alpha + h, beta) - prior(alpha - h, beta)) / (2 * h)) < 1e-5 * max(1.0, abs(d_alpha))
    assert abs(d_beta - (prior(alpha, beta + h) - prior(alpha, beta - h)) / (2 * h)) < 1e-5 * max(1.0, abs(d_beta))


def test_counts_at_the_observation_time_follow_the_exact_distribution() -> None:
    """On the clock F(t) the rate is lambda (m + i), a linear birth process
    with immigration, so the count at T is negative binomial with m
    'successes' and success probability exp(-lambda F(T)); its mean is Eq. 8
    started from time 0."""
    runs = 6000
    lam = 1.072
    counts = np.array([_history(_run({}, s, (T,)), T).size for s in range(runs)])
    q = exp(-lam * float(ndtr((log(T) - MU) / SIGMA)))
    assert abs(float(analytic.rpp_relaxation_cdf(T, MU, SIGMA)) - float(ndtr((log(T) - MU) / SIGMA))) < 1e-15
    mean = M * (1.0 / q - 1.0)
    assert abs(counts.mean() - mean) < 4.0 * sqrt(M * (1.0 - q) / q**2 / runs)
    edges = np.array([0, 22, 26, 29, 32, 35, 38, 41, 44, 48, 53, 60, 10**6])
    expected = runs * np.diff(stats.nbinom.cdf(edges - 1, M, q))
    observed = np.histogram(counts, bins=edges)[0]
    assert expected.min() > 50 and stats.chisquare(observed, expected).pvalue > 1e-3


def test_fitness_estimate_of_eq_6_recovers_the_fitness() -> None:
    """Eq. 6 is n / X with X the integral of the rate over [0, T] divided by
    lambda.  n - lambda X is a martingale with variance E[n], so over many
    histories the sum of n minus lambda times the sum of X is within a few
    sqrt(sum of n) of 0; the pooled estimate, sum n / sum X, is then lambda."""
    runs = 4000
    for lam in (0.5, 1.072, 2.0):
        n_sum = x_sum = 0.0
        for s in range(runs):
            seen = _history(_run({"fitness": lam}, s, (T,)), T)
            n_sum += seen.size
            x_sum += analytic.rpp_exposure(seen, T, MU, SIGMA, M)
        assert abs(n_sum - lam * x_sum) < 4.0 * sqrt(n_sum), (lam, n_sum, x_sum)
        assert abs(n_sum / x_sum - lam) < 4.0 * sqrt(n_sum) / x_sum


def test_prediction_of_eq_8_is_the_conditional_mean() -> None:
    """Eq. 8 with the true fitness, (m + n) exp(lambda (F(t) - F(T))) - m, is
    the mean of the count at t given the history up to T.  So the count at t
    minus the prediction averages to 0 over runs, also within groups of runs
    with few and with many events at T."""
    runs = 6000
    lam = 1.072
    seen = np.empty(runs)
    reached = np.empty(runs)
    for s in range(runs):
        state = _run({}, s)
        seen[s] = _history(state, T).size
        reached[s] = _history(state, LATER).size
    errors = reached - analytic.rpp_prediction(seen, LATER, T, lam, MU, SIGMA, M)
    low = seen <= np.median(seen)
    for part in (np.ones(runs, bool), low, ~low):
        assert abs(errors[part].mean()) < 4.0 * errors[part].std() / sqrt(part.sum())
    # the prediction is not constant: it follows the history
    assert np.corrcoef(seen, reached)[0, 1] > 0.8


def test_bayesian_prediction_of_eq_11_is_unbiased_under_the_prior() -> None:
    """When the fitness of every item is drawn from the gamma prior of Eq. 9,
    Eq. 11 is the mean of the count at t given the history up to T, and the
    posterior of Eq. 10 is the law of the fitness given that history.  So the
    count at t minus the prediction averages to 0, and the position of the
    true fitness within its posterior is uniform."""
    runs = 5000
    alpha, beta = 4.759, 4.440
    fitness = np.random.default_rng(11).gamma(alpha, 1.0 / beta, runs)
    errors = np.empty(runs)
    position = np.empty(runs)
    spread = np.empty(runs)
    for s in range(runs):
        state = _run({"fitness": float(fitness[s])}, s)
        seen = _history(state, T)
        x = analytic.rpp_exposure(seen, T, MU, SIGMA, M)
        errors[s] = _history(state, LATER).size - analytic.rpp_bayes_prediction(
            seen.size, x, LATER, T, MU, SIGMA, M, alpha, beta)
        shape, rate = analytic.rpp_posterior(seen, T, MU, SIGMA, M, alpha, beta)
        assert (shape, rate) == (alpha + seen.size, beta + x)
        position[s] = stats.gamma.cdf(fitness[s], shape, scale=1.0 / rate)
        spread[s] = analytic.rpp_bayes_prediction_variance(seen.size, x, LATER, T, MU, SIGMA, M, alpha, beta)
    assert abs(errors.mean()) < 4.0 * errors.std() / sqrt(runs)
    assert stats.kstest(position, "uniform").pvalue > 1e-3
    # the variance of the arXiv preprint is that of Eq. 8 over the posterior: checked by direct sampling
    seen = _history(_run({}, 3), T)
    x = analytic.rpp_exposure(seen, T, MU, SIGMA, M)
    draws = np.random.default_rng(12).gamma(alpha + seen.size, 1.0 / (beta + x), 400_000)
    sampled = analytic.rpp_prediction(seen.size, LATER, T, draws, MU, SIGMA, M)
    exact = analytic.rpp_bayes_prediction_variance(seen.size, x, LATER, T, MU, SIGMA, M, alpha, beta)
    assert abs(sampled.mean() - analytic.rpp_bayes_prediction(seen.size, x, LATER, T, MU, SIGMA, M, alpha, beta)) \
        < 4.0 * sampled.std() / sqrt(draws.size)
    assert abs(sampled.var() / exact - 1.0) < 0.02
    assert (spread > 0).all()
    # a very sharp prior belief in a tiny fitness predicts no further events (the source's remark on beta -> inf)
    assert abs(analytic.rpp_bayes_prediction(seen.size, x, LATER, T, MU, SIGMA, M, alpha, 1e12) - seen.size) < 1e-6


def test_prior_fit_recovers_the_prior() -> None:
    """Maximising Eq. 12 over alpha and beta on items whose fitness was drawn
    from a gamma prior returns that prior, within the standard errors given by
    the curvature of Eq. 12 at the maximum; the gradients of Eqs. 13 and 14
    vanish there."""
    items = 4000
    alpha, beta = 4.759, 4.440
    fitness = np.random.default_rng(21).gamma(alpha, 1.0 / beta, items)
    counts = np.empty(items)
    exposures = np.empty(items)
    for s in range(items):
        seen = _history(_run({"fitness": float(fitness[s])}, s, (T,)), T)
        counts[s] = seen.size
        exposures[s] = analytic.rpp_exposure(seen, T, MU, SIGMA, M)
    a, b = analytic.rpp_fit_prior(counts, exposures)
    d_a, d_b = analytic.rpp_prior_gradient(counts, exposures, a, b)
    assert abs(d_a) < 1e-3 * items and abs(d_b) < 1e-3 * items
    assert analytic.rpp_prior_log_likelihood(counts, exposures, a, b) >= \
        analytic.rpp_prior_log_likelihood(counts, exposures, alpha, beta)

    h = 1e-3
    def grad(p: float, q: float) -> np.ndarray[Any, np.dtype[np.float64]]:
        return np.array(analytic.rpp_prior_gradient(counts, exposures, p, q))

    hessian = np.column_stack([(grad(a + h, b) - grad(a - h, b)) / (2 * h),
                               (grad(a, b + h) - grad(a, b - h)) / (2 * h)])
    errors = np.sqrt(np.diag(np.linalg.inv(-hessian)))
    assert abs(a - alpha) < 4.0 * errors[0] and abs(b - beta) < 4.0 * errors[1], (a, b, errors)
    assert errors[0] < 0.1 * alpha and errors[1] < 0.1 * beta  # the test has power


def test_run_reports_the_forecast_of_its_own_history() -> None:
    """A run reports the source's estimate and predictions from its own events
    up to T, once it has passed T, and its own count at t once it has passed t."""
    early = simulate(MODEL, None, {}, seed=4, max_time=5.0)
    assert early.stop_reason == "time-limit"
    for key in ("events_at_observation", "estimated_fitness", "predicted_events", "bayes_predicted_events",
                "bayes_prediction_sd", "events_at_prediction"):
        assert np.isnan(early.scalars[key]), key
    middle = simulate(MODEL, None, {}, seed=4, max_time=T)
    done = simulate(MODEL, None, {}, seed=4)
    assert done.stop_reason == "absorbed"
    times = done.events["t"]
    seen = times[times <= T]
    x = analytic.rpp_exposure(seen, T, MU, SIGMA, M)
    lam = seen.size / x
    for run in (middle, done):
        s = run.scalars
        assert s["events_at_observation"] == seen.size
        assert abs(s["estimated_fitness"] - lam) < 1e-12
        by_hand = (M + seen.size) * exp(lam * float(ndtr((log(LATER) - MU) / SIGMA) - ndtr((log(T) - MU) / SIGMA))) - M
        assert abs(s["predicted_events"] - by_hand) < 1e-9
        y = float(ndtr((log(LATER) - MU) / SIGMA) - ndtr((log(T) - MU) / SIGMA))
        bayes = (M + seen.size) * ((4.440 + x) / (4.440 + x - y)) ** (4.759 + seen.size) - M
        assert abs(s["bayes_predicted_events"] - bayes) < 1e-9 and s["bayes_prediction_sd"] > 0
    assert np.isnan(middle.scalars["events_at_prediction"])
    assert done.scalars["events_at_prediction"] == np.count_nonzero(times <= LATER)
    # no event by T: Eq. 6 gives 0 and Eq. 8 predicts nothing, the weakness the prior repairs
    empty = analytic.rpp_forecast(np.empty(0), T, LATER, MU, SIGMA, M, 4.759, 4.440)
    assert empty["estimated_fitness"] == 0.0 and empty["predicted_events"] == 0.0
    assert empty["bayes_predicted_events"] > 0.0
    # the same process as PM-196: equal parameters and seed give the same events
    twin = simulate("PM-196", None, {"fitness": 1.072, "immediacy": MU, "longevity": SIGMA, "m": M}, seed=4)
    assert np.array_equal(twin.events["t"], times)
