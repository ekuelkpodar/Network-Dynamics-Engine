"""Verification of PM-195 Novelty-decay attention model (discounted-growth
rule of engine E5).

Source: Wu, Huberman, 'Novelty and collective attention', Proc. Natl. Acad.
Sci. USA 104, 17599 (2007), read as arXiv:0704.1158v1.  The count obeys
N_t = (1 + r_t X_t) N_(t-1) with independent positive X_t of mean mu and
variance sigma^2 and a novelty factor r_t that decays from r_1 = 1; the source
fits r_t ~ exp(-0.4 t^0.4) and reports a half-life of 69 minutes (Eq. 5).
"""

from __future__ import annotations

from itertools import pairwise
from math import exp, gamma, log, log1p, sqrt
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import integrate, stats

from unde import analytic, ensemble, models
from unde.engines import engine_for
from unde.engines.e5_activity import DiscountedGrowthEngine
from unde.engines.stepped import generator
from unde.run.config import InitSpec, StopSpec
from unde.substrates.wellmixed import NoGraph

Floats = NDArray[np.float64]

MODEL = "PM-195"


def _discount(t: int, a: float, b: float) -> float:
    """r_t = exp(-a (t^b - 1)), written out here independently of the engine."""
    return exp(-a * (t**b - 1.0))


def _series(params: dict[str, Any], seed: int, steps: int) -> Floats:
    spec = models.get(MODEL)
    engine = engine_for(spec.engine, spec.rule)
    assert isinstance(engine, DiscountedGrowthEngine)
    state = engine.initialise(engine.compile(spec, NoGraph(), spec.resolve_params(params)), InitSpec(), seed)
    assert engine.advance(state, StopSpec(max_steps=steps)) == "step-limit"
    return np.asarray([row[0] for row in state.rows], np.float64)


def test_step_multiplies_by_one_plus_discounted_draw() -> None:
    """With the engine's own random draws replayed, every step is
    N_t = (1 + r_t X_t) N_(t-1) with r_t = exp(-a (t^b - 1)), r_1 = 1 and X > 0;
    and the draws have the stated mean and variance for both distributions."""
    mu, ratio, a, b, n0, steps = 0.06, 6.947, 0.4, 0.4, 250.0, 60
    counts = _series({"initial_count": n0}, seed=123, steps=steps)
    rng = generator(123)
    variance = mu / ratio
    expected = [n0]
    for t in range(1, steps + 1):
        x = float(rng.gamma(mu * mu / variance, variance / mu))
        assert x > 0.0
        expected.append(expected[-1] * (1.0 + _discount(t, a, b) * x))
    assert _discount(1, a, b) == 1.0
    np.testing.assert_allclose(counts, expected, rtol=1e-12)
    assert np.all(np.diff(counts) > 0)  # the count can only grow

    # after one step N_1 / N_0 - 1 is X_1 itself (r_1 = 1)
    n = 40_000
    for noise in ("gamma", "lognormal"):
        x1 = ensemble(MODEL, None, {"noise": noise}, n=n, seed=5, max_steps=1).scalars["final_count"] - 1.0
        assert np.all(x1 > 0)
        # standard error of the mean, and of the variance from the sample's own fourth moment
        assert abs(x1.mean() - mu) < 4 * sqrt(variance / n)
        fourth = float(np.mean((x1 - x1.mean()) ** 4))
        assert abs(x1.var() - variance) < 4 * sqrt((fourth - variance**2) / n), noise


def test_mean_and_variance_of_count_match_exact_products() -> None:
    """E[N_t / N_0] = prod (1 + r_s mu) and E[(N_t / N_0)^2] = prod (1 + 2 r_s mu
    + r_s^2 (mu^2 + sigma^2)), exactly, because the X_s are independent."""
    mu, ratio, a, b, steps, n = 0.06, 6.947, 0.4, 0.4, 100, 6_000
    variance = mu / ratio
    shape, scale = mu * mu / variance, variance / mu
    moment = [scale**k * gamma(shape + k) / gamma(shape) for k in range(5)]  # E[X^k] of the gamma law
    assert abs(moment[1] - mu) < 1e-12 and abs(moment[2] - mu * mu - variance) < 1e-12
    m1 = m2 = m4 = 1.0
    for t in range(1, steps + 1):
        r = _discount(t, a, b)
        m1 *= 1 + r * moment[1]
        m2 *= 1 + 2 * r * moment[1] + r * r * moment[2]
        m4 *= (1 + 4 * r * moment[1] + 6 * r**2 * moment[2] + 4 * r**3 * moment[3] + r**4 * moment[4])
    mean, var = analytic.discounted_growth_count_moments(mu, ratio, a, b, steps)
    assert abs(mean - m1) < 1e-12 * m1 and abs(var - (m2 - m1 * m1)) < 1e-10 * m2
    final = ensemble(MODEL, None, n=n, seed=11, max_steps=steps).scalars["final_count"]
    assert abs(final.mean() - m1) < 4 * sqrt((m2 - m1 * m1) / n)
    assert abs(np.mean(final**2) - m2) < 4 * sqrt((m4 - m2 * m2) / n)


def test_log_growth_lies_between_exact_bounds() -> None:
    """Eq. (2): log N_t - log N_0 is the discounted sum of r_s X_s up to second
    order.  Since x - x^2/2 <= log(1 + x) <= x, its mean lies between
    mu sum r_s - (mu^2 + sigma^2) sum r_s^2 / 2 and mu sum r_s."""
    mu, ratio, a, b, steps, n = 0.06, 6.947, 0.4, 0.4, 300, 3_000
    r = np.array([_discount(t, a, b) for t in range(1, steps + 1)])
    upper = mu * r.sum()
    lower = upper - 0.5 * (mu * mu + mu / ratio) * np.sum(r * r)
    assert abs(analytic.discounted_growth_log_moments(mu, ratio, a, b, steps)[0] - upper) < 1e-12
    growth = ensemble(MODEL, None, n=n, seed=17, max_steps=steps).scalars["log_growth"]
    se = growth.std(ddof=1) / sqrt(n)
    assert lower - 4 * se < growth.mean() < upper + 4 * se
    assert upper - lower > 10 * se  # the bracket is wider than the noise, so both ends are tested


def test_log_growth_variance_is_sum_of_squared_discounts() -> None:
    """For small X the variance of the log growth is sigma^2 sum r_s^2 (the
    variance of a sum of independent terms r_s X_s), and its mean mu sum r_s.
    Eq. (3) of the source's preprint prints sigma^2 sum r_s for the variance;
    the simulation follows the sum of squares and is far from the printed form."""
    mu, ratio, a, b, steps, n = 0.002, 200.0, 0.4, 0.4, 300, 3_000
    mean, var = analytic.discounted_growth_log_moments(mu, ratio, a, b, steps)
    r = np.array([_discount(t, a, b) for t in range(1, steps + 1)])
    assert abs(var - mu / ratio * np.sum(r * r)) < 1e-15
    growth = ensemble(MODEL, None, {"mu": mu, "mean_to_variance": ratio}, n=n, seed=23,
                      max_steps=steps).scalars["log_growth"]
    # X is at most a few times 0.002 here, so the second-order terms change the moments by about 1 %;
    # the sampling error of a variance from n nearly normal values is sqrt(2 / n) of it
    assert abs(growth.var(ddof=1) / var - 1.0) < 4 * sqrt(2.0 / n) + 0.02
    assert abs(growth.mean() / mean - 1.0) < 4 * sqrt(var / n) / mean + 0.01
    printed = mu / ratio * r.sum()
    assert printed / var > 3.0 and growth.var(ddof=1) < 0.5 * printed
    # while r_t is still 1 (one step) the ratio mean / variance is mu / sigma^2, as the source states
    one = analytic.discounted_growth_log_moments(mu, ratio, a, b, 1)
    assert abs(one[0] / one[1] - ratio) < 1e-9


def test_half_life_of_eq_5_is_69_minutes() -> None:
    """Eq. (5): the tau with integral_0^tau exp(-0.4 t^0.4) dt equal to half the
    integral to infinity; the source reports 'tau = 69 minutes'."""
    tau = analytic.novelty_half_life(0.4, 0.4)
    assert round(tau) == 69

    def f(t: float) -> float:
        return exp(-0.4 * t**0.4)

    # the integrand has an infinite slope at 0 and a long tail: integrate in pieces
    pieces = [0.0, 1.0, tau, 1e3, 1e4, 1e5, 1e6]
    parts = [integrate.quad(f, lo, hi, limit=200)[0] for lo, hi in pairwise(pieces)]
    whole = sum(parts) + integrate.quad(f, 1e6, np.inf, limit=200)[0]
    assert abs(whole - gamma(2.5) / (0.4 * 0.4**2.5)) < 1e-6 * whole
    assert abs(sum(parts[:2]) / whole - 0.5) < 1e-6
    # an exponential decay exp(-a t) has half-life ln 2 / a
    assert abs(analytic.novelty_half_life(0.25, 1.0) - log(2.0) / 0.25) < 1e-9


def test_without_decay_log_growth_is_a_random_walk() -> None:
    """With a = 0 the novelty stays 1 and log N_t is a sum of t independent
    copies of log(1 + X): mean t E[log(1 + X)] and variance t Var[log(1 + X)],
    here computed by integrating over the log-normal density of X."""
    mu, ratio, steps, n = 0.05, 20.0, 100, 3_000
    variance = mu / ratio
    spread = log1p(variance / mu**2)
    law = stats.lognorm(s=sqrt(spread), scale=exp(log(mu) - 0.5 * spread))
    assert abs(law.mean() - mu) < 1e-12 and abs(law.var() - variance) < 1e-12
    m1 = integrate.quad(lambda x: log1p(x) * law.pdf(x), 0, np.inf, limit=200)[0]
    m2 = integrate.quad(lambda x: log1p(x) ** 2 * law.pdf(x), 0, np.inf, limit=200)[0]
    growth = ensemble(MODEL, None, {"mu": mu, "mean_to_variance": ratio, "decay_rate": 0.0,
                                    "noise": "lognormal"}, n=n, seed=29, max_steps=steps).scalars["log_growth"]
    var = steps * (m2 - m1 * m1)
    assert abs(growth.mean() - steps * m1) < 4 * sqrt(var / n)
    # the sum of 100 terms is close to normal, so its sample variance has relative error sqrt(2 / n)
    assert abs(growth.var(ddof=1) / var - 1.0) < 4 * sqrt(2.0 / n)
