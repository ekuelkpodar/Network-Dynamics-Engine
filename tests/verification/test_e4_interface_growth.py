"""PM-245 KPZ interface growth (Kardar, Parisi, Zhang 1986) against results
that do not come from the engine: the equation on four sites worked by hand,
the source's exact solution of the noise-free equation (Eq. 4), the exact
variance of the linear equation, the stationary distribution that the source's
fluctuation-dissipation theorem requires, and the growth exponent 1/3."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest

from unde import analytic, simulate
from unde.engines.e4_interface import growth_rate
from unde.run.config import InitSpec

MODEL = "PM-245"


def test_growth_rate_is_the_discrete_equation_on_four_sites() -> None:
    """Heights (0, 1, 3, 2) on a ring, nu = 2, lambda = 3, dx = 0.5, by hand.

    Site 1: a = 3 - 1 = 2, b = 1 - 0 = 1; smoothing 2 (2 - 1) / 0.25 = 8;
    nonlinear term (3/2) (4 + 2 + 1) / (3 * 0.25) = 14; together 22.
    """
    rate = growth_rate(np.array([0.0, 1.0, 3.0, 2.0]), 2.0, 3.0, 0.5)
    # site 0: a = 1, b = -2: 2 * 3 / 0.25 = 24 and 1.5 * (1 - 2 + 4) / 0.75 = 6
    # site 2: a = -1, b = 2: 2 * (-3) / 0.25 = -24 and 1.5 * (1 - 2 + 4) / 0.75 = 6
    # site 3: a = -2, b = -1: 2 * (-1) / 0.25 = -8 and 1.5 * (4 + 2 + 1) / 0.75 = 14
    assert rate == pytest.approx([30.0, 22.0, -18.0, 6.0], abs=1e-12)
    # for a constant slope s the nonlinear term is (lambda / 2) s^2 away from the ends of the ramp
    ramp = growth_rate(0.3 * 0.5 * np.arange(8.0), 2.0, 3.0, 0.5)
    assert ramp[1:-1] == pytest.approx(1.5 * 0.09, abs=1e-12)


def _noise_free_error(sites: int) -> float:
    """Largest difference at time 4 between the run and Eq. (4), for a cosine
    of period 16 followed on ``sites`` sites."""
    nu, lam, period, end = 1.0, 3.0, 16.0, 4.0
    dx = period / sites

    def start(x: float) -> float:
        return math.cos(2.0 * math.pi * x / period)

    x = dx * np.arange(sites)
    r = simulate(MODEL, params={"nu": nu, "lam": lam, "D": 0.0, "sites": sites, "dx": dx,
                                "dt": 0.1 * dx * dx / nu},
                 initial=InitSpec(mode="values", values=[start(v) for v in x]), max_time=end)
    exact = np.array([analytic.kpz_deterministic_height(float(v), end, nu, lam, start) for v in x])
    return float(np.abs(r.events["height"] - exact).max())


def test_noise_free_equation_follows_the_exact_solution_of_equation_4() -> None:
    """Without noise the source solves its equation exactly (Eq. 4).  The run
    on sites differs from it by an error of second order in the spacing: it
    falls by four when the number of sites doubles.  The profile has changed
    much by the time of the comparison (from a cosine between -1 and 1 to
    heights between -0.29 and 0.68)."""
    errors = [_noise_free_error(n) for n in (32, 64, 128)]
    assert errors[2] < 4e-4
    for coarse, fine in pairwise(errors):
        assert 3.6 < coarse / fine < 4.4


def test_uniformly_moving_solution_of_the_source_solves_the_equation() -> None:
    """The source's h = (2 nu / lambda) [ln cos(kx) - nu k^2 t] has the rate of
    change -2 nu^2 k^2 / lambda everywhere.  The discrete growth rate of that
    profile, taken well inside one arch of the cosine, tends to this value."""
    nu, lam, k = 0.7, 1.9, 0.4
    for dx, tol in ((0.02, 2e-4), (0.01, 5e-5)):
        x = dx * np.arange(-60, 61)
        rate = growth_rate(2.0 * nu / lam * np.log(np.cos(k * x)), nu, lam, dx)[5:-5]
        assert np.abs(rate + 2.0 * nu * nu * k * k / lam).max() < tol


def test_width_of_the_linear_equation_has_the_exact_variance() -> None:
    """lambda = 0: every Fourier mode is an Ornstein-Uhlenbeck process, so the
    mean squared width from a flat start is known exactly, also for the
    integration scheme itself.  600 runs on 32 sites at time 4, while the width
    still grows; the tolerance is four standard errors of the sample mean."""
    sites, end, dt, n = 32, 4.0, 0.02, 600
    w2 = np.array([simulate(MODEL, params={"lam": 0.0, "sites": sites, "dt": dt}, max_time=end,
                            seed=k).scalars["final_width"] ** 2 for k in range(n)])
    scheme = analytic.edwards_wilkinson_width_squared(sites, 1.0, 1.0, 1.0, end, dt)
    exact = analytic.edwards_wilkinson_width_squared(sites, 1.0, 1.0, 1.0, end)
    assert scheme == pytest.approx(exact, rel=2e-3)  # the step is short enough
    assert abs(w2.mean() - scheme) < 4.0 * w2.std(ddof=1) / math.sqrt(n)
    # and the value is far from the stationary one: the test is of the growth
    assert scheme < 0.6 * analytic.kpz_stationary_width_squared(sites, 1.0, 1.0, 1.0)


def test_stationary_width_is_that_of_the_linear_equation() -> None:
    """The source, case (a): in one dimension a fluctuation-dissipation theorem
    holds, so that the stationary fluctuations are those of the "ideal"
    interface.  On a ring of 16 sites the stationary mean squared width of the
    linear equation is exactly (n^2 - 1) / (12 n) = 1.328 (nu = D = dx = 1).
    With lambda = 3 the width, averaged over times 20 to 100 of 120 runs (the
    slowest mode relaxes in 6.5 time units), must agree with it; the tolerance
    is four standard errors of the mean over the runs."""
    sites, n = 16, 120
    per_run = []
    for k in range(n):
        r = simulate(MODEL, params={"lam": 3.0, "sites": sites}, max_time=100.0, seed=1000 + k)
        per_run.append(float(np.mean(r.series["width"][r.t >= 20.0] ** 2)))
    mean, sem = float(np.mean(per_run)), float(np.std(per_run, ddof=1) / math.sqrt(n))
    exact = analytic.kpz_stationary_width_squared(sites, 1.0, 1.0, 1.0)
    assert exact == pytest.approx(255.0 / 192.0)
    assert sem < 0.03 * exact  # the comparison is sharp to a few percent
    assert abs(mean - exact) < 4.0 * sem
    assert r.scalars["stationary_width"] == pytest.approx(math.sqrt(exact))


def test_width_grows_with_the_exponent_one_third() -> None:
    """The source's central result for a line: z = 3/2 and chi = 1/2, so the
    width grows as t^(chi/z) = t^(1/3); without the nonlinear term as t^(1/4).
    24 runs on 2048 sites (far from saturation at time 200), exponent fitted
    over times 20 to 200 in every run.  The mean must agree with 1/3 within
    three standard errors and must exclude 1/4 by the same margin."""
    n = 24
    fitted = np.array([simulate(MODEL, params={"lam": 3.0, "sites": 2048}, max_time=200.0,
                                seed=100 + k).scalars["growth_exponent"] for k in range(n)])
    mean, sem = float(fitted.mean()), float(fitted.std(ddof=1) / math.sqrt(n))
    chi, z, beta = analytic.kpz_exponents()
    assert (chi, z) == (0.5, 1.5) and beta == pytest.approx(1.0 / 3.0)
    assert abs(mean - beta) < 3.0 * sem
    assert mean - analytic.kpz_exponents(nonlinear=False)[2] > 3.0 * sem


def test_linear_equation_grows_with_the_exponent_one_quarter() -> None:
    """The same measurement with lambda = 0 gives 1/4, so the test above does
    distinguish the two growth laws.  The expected value of the fit is taken
    from the exact variance of the linear equation on the sites: 0.2475 over
    these times, a little below the 1/4 of the continuous line."""
    n = 12
    fitted = np.array([simulate(MODEL, params={"lam": 0.0, "sites": 2048}, max_time=200.0,
                                seed=300 + k).scalars["growth_exponent"] for k in range(n)])
    t = np.linspace(20.0, 200.0, 181)
    w2 = [analytic.edwards_wilkinson_width_squared(2048, 1.0, 1.0, 1.0, float(v)) for v in t]
    expected = 0.5 * float(np.polyfit(np.log(t), np.log(w2), 1)[0])
    assert expected == pytest.approx(0.2475, abs=5e-4)
    assert abs(float(fitted.mean()) - expected) < 3.0 * float(fitted.std(ddof=1)) / math.sqrt(n)


def test_run_is_refused_when_the_step_is_too_long_and_stops_when_it_diverges() -> None:
    with pytest.raises(ValueError, match="too long"):
        simulate(MODEL, params={"dt": 0.2}, max_time=1.0)
    # a huge nonlinear term makes the explicit scheme blow up: the run says so
    with pytest.raises(RuntimeError, match="unstable"), np.errstate(all="ignore"):
        simulate(MODEL, params={"lam": 400.0, "dt": 0.1}, max_time=50.0, seed=1)
