"""Verification of the order-up-to retailer with correlated demand (PM-141).

Source: Lee, Padmanabhan, Whang, 'Information Distortion in a Supply Chain:
The Bullwhip Effect', Management Science 43(4), 546-558 (1997), Sec. 3.1.

The source has no simulation and no numerical example; it has the demand
process, the order-up-to level (Eq. 3.2), the order (Eq. 3.3) and the
variance of the orders in closed form (Eq. 3.5, Theorem 1).  Three kinds of
check:

* Exact, period by period: the orders of a run are the differences of the
  order-up-to levels of Eq. 3.2 plus the last demand, with the levels built
  here from the forecast of the demand (not from the closed form the engine
  uses); with rho = 0 every order repeats the last demand.
* Statistical, against the closed form: the measured variance of the orders
  against Eq. 3.5 for five pairs (rho, nu), and the two statements of
  Theorem 1.  Tolerances are five standard errors, the standard error taken
  from the spread over independent runs.
* The demand itself: its residuals are independent normal draws of the
  stated size and its mean and variance are the long-run values.

One test records an error of the source: the variance printed above Eq. 3.2
for the demand over the lead time leaves out the covariances between
periods.  The orders do not depend on it.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

import unde
import unde.analytic as an

MODEL = "PM-141"

#: (rho, nu): the default, no lead time, strong memory, memory near 1, negative memory
CASES = [(0.5, 3), (0.3, 0), (0.8, 5), (0.9, 1), (-0.4, 2)]


def _mean_and_error(values: np.ndarray) -> tuple[float, float]:
    return float(values.mean()), float(values.std(ddof=1) / math.sqrt(values.size))


@pytest.mark.parametrize(("rho", "nu"), [*CASES, (0.6, 7), (-0.7, 4)])
def test_orders_follow_from_the_order_up_to_levels(rho: float, nu: int) -> None:
    d, sigma = 50.0, 4.0
    out = unde.simulate(MODEL, seed=11, params={"d": d, "rho": rho, "sigma": sigma, "lead_time": nu,
                                                "periods": 300})
    demand, order = out.series["demand"], out.series["order"]
    assert out.stop_reason == "absorbed" and len(out.t) == 301 and out.scalars["periods"] == 301

    def forecast(last: float) -> float:
        # expected demand of the next nu + 1 periods, by iterating the demand process without noise
        total, level = 0.0, last
        for _ in range(nu + 1):
            level = d + rho * level
            total += level
        return total

    # the order-up-to level of Eq. 3.2 is this forecast plus a constant (the safety stock); the
    # order of period t is S_t - S_(t-1) + D_(t-1) (first line of Eq. 3.3), so the constant drops out
    levels = np.array([forecast(x) for x in demand])
    expected = levels[1:-1] - levels[:-2] + demand[1:-1]
    assert order[2:] == pytest.approx(expected, rel=1e-12, abs=1e-9)
    # the closed forms of the source: the forecast (M of Sec. 3.1) and the factor of Eq. 3.3
    assert an.lead_time_demand_mean(d, rho, nu, 37.0) == pytest.approx(forecast(37.0), rel=1e-13)
    weight = sum(rho ** k for k in range(1, nu + 2))
    assert an.order_up_to_signal_weight(rho, nu) == pytest.approx(weight, rel=1e-13)
    assert out.scalars["signal_weight"] == pytest.approx(weight, rel=1e-13)
    # the second line of Eq. 3.3: the last demand plus the factor times its last change
    assert order[2:] == pytest.approx(demand[1:-1] + weight * (demand[1:-1] - demand[:-2]), rel=1e-12, abs=1e-9)


def test_demand_is_the_stated_process() -> None:
    d, rho, sigma, n = 100.0, 0.5, 10.0, 100_000
    out = unde.simulate(MODEL, seed=3, params={"d": d, "rho": rho, "sigma": sigma, "periods": n})
    demand = out.series["demand"]
    noise = demand[1:] - d - rho * demand[:-1]
    # independent normal draws with mean 0 and standard deviation sigma
    assert abs(noise.mean()) < 5 * sigma / math.sqrt(n)
    assert noise.std() == pytest.approx(sigma, abs=5 * sigma / math.sqrt(2 * n))
    lag = float(np.corrcoef(noise[1:], noise[:-1])[0, 1])
    assert abs(lag) < 5 / math.sqrt(n)
    kurtosis = float(np.mean((noise / noise.std()) ** 4))
    assert kurtosis == pytest.approx(3.0, abs=5 * math.sqrt(24 / n))
    # the noise of a period is independent of the demand before it
    assert abs(float(np.corrcoef(noise, demand[:-1])[0, 1])) < 5 / math.sqrt(n)
    # the run starts in the long-run state: mean d / (1 - rho) and variance sigma^2 / (1 - rho^2)
    # over independent runs, from the first period on
    runs = unde.ensemble(MODEL, n=400, seed=8, params={"d": d, "rho": rho, "sigma": sigma, "periods": 500})
    mean, error = _mean_and_error(runs.scalars["demand_mean"])
    assert mean == pytest.approx(an.correlated_demand_mean(d, rho), abs=5 * error) and error < 0.1
    assert an.correlated_demand_mean(d, rho) == 200.0
    variance, error = _mean_and_error(runs.scalars["demand_variance"])
    assert variance == pytest.approx(100.0 / 0.75, abs=5 * error) and error < 1.0
    # ... and already in the first two periods of a run (period 0 and one step)
    early = unde.ensemble(MODEL, n=4000, seed=9, params={"d": d, "rho": rho, "sigma": sigma, "periods": 1})
    assert np.all(early.scalars["periods"] == 2)
    mean, error = _mean_and_error(early.scalars["demand_mean"])
    assert mean == pytest.approx(200.0, abs=5 * error)
    variance, error = _mean_and_error(early.scalars["demand_variance"])
    assert variance == pytest.approx(100.0 / 0.75, abs=5 * error) and error < 3.0


@pytest.mark.parametrize(("rho", "nu"), CASES)
def test_order_variance_matches_equation_3_5(rho: float, nu: int) -> None:
    sigma = 10.0
    runs = unde.ensemble(MODEL, n=300, seed=21, params={"rho": rho, "sigma": sigma, "lead_time": nu,
                                                       "periods": 2000})
    # Eq. 3.5, written out here
    printed = (sigma ** 2 / (1 - rho ** 2)
               + 2 * rho * (1 - rho ** (nu + 1)) * (1 - rho ** (nu + 2)) / ((1 + rho) * (1 - rho) ** 2) * sigma ** 2)
    assert an.order_up_to_order_variance(rho, sigma, nu) == pytest.approx(printed, rel=1e-13)
    assert runs.scalars["order_variance_theory"][0] == pytest.approx(printed, rel=1e-13)
    measured, error = _mean_and_error(runs.scalars["order_variance"])
    assert measured == pytest.approx(printed, abs=5 * error)
    assert error < 0.02 * printed  # the comparison resolves 10 % of the value
    demand, error = _mean_and_error(runs.scalars["demand_variance"])
    assert demand == pytest.approx(sigma ** 2 / (1 - rho ** 2), abs=5 * error)


def test_equation_3_5_by_hand() -> None:
    # defaults: Var(D) = 100 / 0.75; the extra term is 2 * 0.5 * (1 - 1/16) * (1 - 1/32) / (1.5 * 0.25) * 100
    assert an.order_up_to_order_variance(0.5, 10.0, 3) == pytest.approx(100 / 0.75 + 242.1875, rel=1e-14)
    assert an.order_up_to_amplification(0.5, 3) == pytest.approx((100 / 0.75 + 242.1875) / (100 / 0.75), rel=1e-14)
    # the source's remark after Eq. 3.5 for nu = 0: Var(z) = Var(D) + 2 rho sigma^2 (printed without sigma^2)
    for rho in (0.1, 0.5, 0.9):
        assert an.order_up_to_order_variance(rho, 3.0, 0) == pytest.approx(
            an.correlated_demand_variance(rho, 3.0) + 2 * rho * 9.0, rel=1e-13)


def test_theorem_1_amplification_and_lead_time() -> None:
    # (a) and (b) in the closed form: above the variance of the demand, and growing with the lead time
    for rho in (0.05, 0.3, 0.6, 0.95):
        ratios = [an.order_up_to_amplification(rho, nu) for nu in range(12)]
        assert ratios[0] > 1.0 and all(b > a for a, b in itertools.pairwise(ratios))
        assert ratios[-1] < 1.0 + 2.0 * rho / (1.0 - rho)  # the limit of very long lead times
    # and in runs: rho = 0.6 with lead times 0, 2 and 6
    measured = []
    for nu in (0, 2, 6):
        runs = unde.ensemble(MODEL, n=300, seed=5 + nu, params={"rho": 0.6, "lead_time": nu, "periods": 2000})
        ratio, error = _mean_and_error(runs.scalars["variance_ratio"])
        measured.append((ratio, error))
        assert ratio - 5 * error > 1.0
    for (low, e_low), (high, e_high) in itertools.pairwise(measured):
        assert high - low > 5 * math.hypot(e_low, e_high)


def test_no_memory_no_amplification() -> None:
    # the source's starting point (Sec. 3): without forecasting from past demand the order of
    # each period equals the demand of the period before, whatever the lead time
    for nu in (0, 4):
        out = unde.simulate(MODEL, seed=2, params={"rho": 0.0, "lead_time": nu, "periods": 500})
        assert np.array_equal(out.series["order"][1:], out.series["demand"][:-1])
        assert out.scalars["variance_ratio_theory"] == 1.0 and out.scalars["signal_weight"] == 0.0
    # with negative memory the closed form gives less variance in the orders than in the demand
    assert an.order_up_to_amplification(-0.5, 2) < 1.0


def test_printed_variance_of_lead_time_demand_omits_covariances() -> None:
    """The quantity the source calls Sigma (above Eq. 3.2) against the variance of the
    total demand of the next nu + 1 periods, exactly and in a run."""
    rho, sigma, nu, d = 0.5, 10.0, 3, 100.0
    # D_k - E[D_k | D_0] = sum_(i<=k) rho^(k-i) u_i: a lower triangular matrix applied to the noise
    a = np.array([[rho ** (k - i) if i <= k else 0.0 for i in range(nu + 1)] for k in range(nu + 1)])
    cov = sigma ** 2 * a @ a.T
    exact = float(np.ones(nu + 1) @ cov @ np.ones(nu + 1))
    assert an.lead_time_demand_variance(rho, sigma, nu) == pytest.approx(exact, rel=1e-13)
    # what the source prints is the sum of the variances of the single demands (the diagonal)
    assert an.lead_time_demand_variance(rho, sigma, nu, as_printed=True) == pytest.approx(float(np.trace(cov)),
                                                                                          rel=1e-13)
    assert exact == pytest.approx(982.8125, rel=1e-12) and float(np.trace(cov)) == pytest.approx(489.0625, rel=1e-12)
    # the two agree without a lead time and without memory
    for r, n in ((0.5, 0), (0.0, 3)):
        assert an.lead_time_demand_variance(r, sigma, n) == pytest.approx(
            an.lead_time_demand_variance(r, sigma, n, as_printed=True), rel=1e-13)
    # in a run: forecast errors of the total demand over separate stretches of nu + 1 periods
    out = unde.simulate(MODEL, seed=4, params={"d": d, "rho": rho, "sigma": sigma, "lead_time": nu,
                                               "periods": 100_000})
    demand = out.series["demand"][: 100_000 - 100_000 % (nu + 2)].reshape(-1, nu + 2)
    errors = demand[:, 1:].sum(axis=1) - np.array([an.lead_time_demand_mean(d, rho, nu, x) for x in demand[:, 0]])
    spread = math.sqrt(2 / errors.size)  # relative standard error of a variance of normal values
    assert abs(errors.mean()) < 5 * math.sqrt(exact / errors.size)
    assert float(np.mean(errors ** 2)) == pytest.approx(exact, rel=5 * spread)
    assert abs(float(np.mean(errors ** 2)) - 489.0625) > 0.4 * exact  # far from the printed value
