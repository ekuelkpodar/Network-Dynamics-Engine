"""Verification of PM-145 Hawkes intensity process (intensity-recursion rule
of engine E5).

Source: Rizoiu, Xie, Sanner, Cebrian, Yu, Van Hentenryck, 'Expecting to be
HIP: Hawkes intensity processes for social media popularity', WWW 2017, read
as arXiv:1602.06033v8 (main text and online appendix).  The expected event
rate obeys xi[t] = gamma 1[t = 0] + eta 1[t > 0] + mu s[t]
+ C sum over lags 1..t of xi[t - lag] (lag + c)^-(1 + theta) (Eqs. 4, 5;
appendix Eq. 34).

Checks: a number printed in the source (the endogenous response of a fitted
video), the run against a direct solution of the linear system, the
properties the source proves (linearity, time invariance, sliced responses),
and closed forms for the sum of the impulse response and for the branching
factor.
"""

from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
from scipy import integrate
from scipy.special import zeta

from unde import analytic, models, simulate

MODEL = "PM-145"
Floats = np.ndarray[Any, np.dtype[np.float64]]


def _solve(drive: Floats, scale: float, cutoff: float, exponent: float) -> Floats:
    """xi from (I - K) xi = drive, K[t, j] = scale (t - j + cutoff)^-(1 + exponent) for j < t."""
    n = drive.size
    lag = np.arange(n)[:, None] - np.arange(n)[None, :]
    k = np.where(lag >= 1, scale * (np.maximum(lag, 1) + cutoff) ** (-(1.0 + exponent)), 0.0)
    return np.asarray(np.linalg.solve(np.eye(n) - k, drive), np.float64)


def test_published_endogenous_response_of_the_default_video() -> None:
    """Fig. 2(a) prints, for video WKJoBeeSWhc, theta = 0.41, c = 3.26,
    C = 0.95 and the endogenous response A = 1.72e19, the impulse response
    summed over 10,000 time steps (Sec. 2.5).  The process is above its
    critical point, so A is very sensitive to the parameters, which are
    printed to two or three figures: over the range the rounding allows, A
    runs from about 3e16 to 1.4e22.  The printed value must lie in that range;
    the printed parameters themselves give 1.68e19, 2 per cent below it."""
    spec = models.get(MODEL)
    printed = {"mu": 42.85, "theta": 0.41, "c": 3.26, "C": 0.95, "gamma": 13.16, "eta": 4.35e-10}
    assert {k: spec.param(k).default for k in printed} == printed
    corners = [analytic.hip_endogenous_response(big_c, c, theta)
               for big_c, c, theta in product((0.945, 0.955), (3.255, 3.265), (0.405, 0.415))]
    assert min(corners) < 1.72e19 < max(corners)
    assert min(corners) > 1e16 and max(corners) < 1e23
    nominal = analytic.hip_endogenous_response(0.95, 3.26, 0.41)
    assert min(corners) < nominal < max(corners)
    # the sum is over the solution of the linear system, here for the first 400 of the 10,000 steps
    unit = np.zeros(400)
    unit[0] = 1.0
    assert np.allclose(analytic.hip_impulse_response(400, 0.95, 3.26, 0.41), _solve(unit, 0.95, 3.26, 0.41),
                       rtol=1e-10)
    assert simulate(MODEL, None, {}, seed=0).scalars["endogenous_response"] == nominal
    # Fig. 4(b): a video with A = 1 is one whose views set off no further views
    assert analytic.hip_endogenous_response(0.0, 1.0, 1.0) == 1.0


def test_run_solves_the_linear_system_of_eq_4() -> None:
    """Eqs. 4 and 5 are a lower-triangular linear system for xi[0..T]; a run
    gives its solution, here for random promotion series and three kernels,
    with the split into the outside and the inside part."""
    rng = np.random.default_rng(3)
    for scale, cutoff, exponent in ((0.95, 3.26, 0.41), (0.008, 0.46, 5.37), (0.167, 0.174, 0.066)):
        steps = 150
        promotion = rng.poisson(4.0, 100).astype(float)  # shorter than the run: 0 after its end
        mu, shock, background = 7.5, 20.0, 1.5
        run = simulate(MODEL, None, {"mu": mu, "C": scale, "c": cutoff, "theta": exponent, "gamma": shock,
                                     "eta": background, "promotion": promotion.tolist()},
                       seed=1, max_steps=steps)
        assert run.stop_reason == "step-limit" and np.array_equal(run.t, np.arange(steps + 1.0))
        seen = np.zeros(steps + 1)
        seen[:100] = promotion
        drive = mu * seen + background
        drive[0] = mu * seen[0] + shock
        exact = _solve(drive, scale, cutoff, exponent)
        assert np.allclose(run.series["intensity"], exact, rtol=1e-9)
        assert np.allclose(run.series["from outside"], drive, rtol=1e-12)
        assert np.allclose(run.series["from earlier steps"], exact - drive, rtol=1e-7, atol=1e-9)
        assert np.allclose(run.series["total so far"], np.cumsum(exact), rtol=1e-9)
        assert abs(run.scalars["total"] - exact.sum()) < 1e-9 * exact.sum()
        assert abs(run.scalars["total_from_outside"] - drive.sum()) < 1e-9 * drive.sum()
        assert np.allclose(analytic.hip_intensity(promotion, steps, mu, scale, cutoff, exponent, shock,
                                                  background), exact, rtol=1e-9)
    # the first steps by hand: xi[0] = gamma + mu s[0]; xi[1] = eta + mu s[1] + C xi[0] (1 + c)^-(1 + theta)
    run = simulate(MODEL, None, {"promotion": [2.0, 3.0]}, seed=1, max_steps=2)
    first = 13.16 + 42.85 * 2.0
    second = 4.35e-10 + 42.85 * 3.0 + 0.95 * first * 4.26 ** -1.41
    third = 4.35e-10 + 0.95 * (second * 4.26 ** -1.41 + first * 5.26 ** -1.41)
    assert np.allclose(run.series["intensity"], [first, second, third], rtol=1e-12)


def test_response_is_linear_and_time_invariant() -> None:
    """Corollary 2.2: for the same item, the input a s[t - t0] gives the
    output a xi[t - t0]; and the outputs of two inputs add."""
    rng = np.random.default_rng(8)
    kernel = (0.6, 1.3, 0.8)
    one, two = rng.poisson(3.0, 60).astype(float), rng.poisson(1.0, 60).astype(float)
    xi_one = analytic.hip_intensity(one, 200, 5.0, *kernel)
    xi_two = analytic.hip_intensity(two, 200, 5.0, *kernel)
    assert np.allclose(analytic.hip_intensity(2.5 * one + two, 200, 5.0, *kernel), 2.5 * xi_one + xi_two, rtol=1e-10)
    shifted = analytic.hip_intensity(np.concatenate([np.zeros(17), 3.0 * one]), 200, 5.0, *kernel)
    assert np.all(shifted[:17] == 0.0) and np.allclose(shifted[17:], 3.0 * xi_one[: 200 - 16], rtol=1e-10)
    # through the engine as well
    run = simulate(MODEL, None, {"mu": 5.0, "C": 0.6, "c": 1.3, "theta": 0.8, "gamma": 0.0, "eta": 0.0,
                                 "promotion": np.concatenate([np.zeros(17), 3.0 * one]).tolist()},
                   seed=0, max_steps=200)
    assert np.allclose(run.series["intensity"], shifted, rtol=1e-10)


def test_sliced_responses_of_lemma_2_3() -> None:
    """Lemma 2.3, Eq. 8: the intensity is the sum of impulse responses, each
    shifted to a time step and scaled by the outside drive of that step
    (here mu s[t] and the two unobserved terms)."""
    rng = np.random.default_rng(9)
    steps = 180
    for kernel in ((0.95, 3.26, 0.41), (0.3, 0.5, 1.5)):
        promotion = rng.poisson(2.0, steps + 1).astype(float)
        mu, shock, background = 3.0, 11.0, 0.7
        xi = analytic.hip_intensity(promotion, steps, mu, *kernel, shock, background)
        response = analytic.hip_impulse_response(steps + 1, *kernel)
        drive = mu * promotion + background
        drive[0] = mu * promotion[0] + shock
        sliced = np.convolve(drive, response)[: steps + 1]
        assert np.allclose(xi, sliced, rtol=1e-10)
        assert response[0] == 1.0 and abs(response[1] - kernel[0] * (1.0 + kernel[1]) ** -(1.0 + kernel[2])) < 1e-15


def test_endogenous_response_below_the_critical_point() -> None:
    """The appendix (Sec. 1.3) gives A = 1 + n + n^2 + ... = 1 / (1 - n) below
    the critical point, n being the mean number of direct descendants of an
    event.  In the discrete recursion the direct descendants of one unit are
    the sum of the kernel over the lags 1, 2, ..., which is C zeta(1 + theta,
    1 + c), so the impulse response sums to 1 / (1 - C zeta(1 + theta, 1 + c));
    with a fast-decaying kernel 10,000 steps hold all of it."""
    for scale, cutoff, exponent in ((0.5, 1.0, 2.0), (0.008, 0.46, 5.37), (2.0, 0.8, 3.0)):
        total = scale * float(zeta(1.0 + exponent, 1.0 + cutoff))
        assert abs(analytic.hip_kernel_sum(scale, cutoff, exponent) - total) < 1e-15
        direct = scale * float(np.sum((np.arange(1, 2_000_001) + cutoff) ** (-(1.0 + exponent))))
        assert total < 1.0 and abs(direct - total) < 1e-6
        found = analytic.hip_endogenous_response(scale, cutoff, exponent)
        assert abs(found * (1.0 - total) - 1.0) < 1e-5, (found, total)
    # above the critical point the sum keeps growing with the number of steps
    assert analytic.hip_kernel_sum(0.95, 3.26, 0.41) > 1.0
    assert analytic.hip_endogenous_response(0.95, 3.26, 0.41, 2000) > 10 * analytic.hip_endogenous_response(
        0.95, 3.26, 0.41, 1000)


def test_branching_factor_is_the_integral_of_the_kernel() -> None:
    """Appendix Eq. 31: n = C / (theta c^theta) is the integral of
    C (tau + c)^-(1 + theta) over tau from 0 to infinity.  The sum over whole
    lags that the recursion uses is smaller, since the kernel decreases."""
    for scale, cutoff, exponent in ((0.95, 3.26, 0.41), (0.008, 0.46, 5.37), (0.167, 0.174, 0.066)):
        n = analytic.hip_branching_factor(scale, cutoff, exponent)
        # with tau + c = c exp(x): the kernel (tau + c)^-(1 + theta) times d tau = c exp(x) dx, in logarithms
        def integrand(x: float, c: float = cutoff, theta: float = exponent, big_c: float = scale) -> float:
            log_shifted = np.log(c) + x
            return float(big_c * np.exp(-(1.0 + theta) * log_shifted + log_shifted))

        mapped = integrate.quad(integrand, 0.0, np.inf)[0]
        assert abs(mapped - n) < 1e-7 * n
        assert analytic.hip_kernel_sum(scale, cutoff, exponent) < n
    assert simulate(MODEL, None, {}, seed=0).scalars["branching_factor"] == analytic.hip_branching_factor(
        0.95, 3.26, 0.41)


def test_limits_end_a_run() -> None:
    """A run has no end of its own: it stops at 120 steps unless told
    otherwise, with 'size-limit' when the intensity outgrows floating point,
    and never holds more than the engine's limit of time steps.  Seeds do not
    matter."""
    plain = simulate(MODEL, None, {}, seed=1)
    assert plain.stop_reason == "step-limit" and plain.scalars["steps"] == 120 and plain.t[-1] == 120.0
    again = simulate(MODEL, None, {}, seed=2)
    assert np.array_equal(plain.series["intensity"], again.series["intensity"])
    grown = simulate(MODEL, None, {"C": 50.0}, seed=1, max_steps=50_000)
    assert grown.stop_reason == "size-limit" and grown.scalars["steps"] < 2000
    assert np.isfinite(grown.series["intensity"]).all() and np.isinf(grown.scalars["endogenous_response"])
    from unde.engines import RULE_ENGINES

    engine = RULE_ENGINES["E5", "intensity-recursion"]
    old = engine.history_limit  # type: ignore[attr-defined]
    try:
        engine.history_limit = 300  # type: ignore[attr-defined]
        capped = simulate(MODEL, None, {"C": 0.1}, seed=1, max_steps=10_000)
    finally:
        engine.history_limit = old  # type: ignore[attr-defined]
    assert capped.stop_reason == "size-limit" and capped.scalars["steps"] == 299
