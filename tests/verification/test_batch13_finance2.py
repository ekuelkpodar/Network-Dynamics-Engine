"""Verification of the Diamond-Dybvig bank run (PM-253) against the source:
Diamond & Dybvig, 'Bank Runs, Deposit Insurance, and Liquidity', J. Polit.
Econ. 91, 401-419 (1983).

The formulas of the source used as references are written out here and do not
call the engine's own payoff functions.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.optimize import brentq

import unde.analytic as an
from unde import simulate


def v2(f: float, r1: float, big_r: float) -> float:
    """Eq. 3 of the source."""
    return max(big_r * (1.0 - r1 * f) / (1.0 - f), 0.0)


def optimum(big_r: float, t: float, gamma: float, rho: float) -> tuple[float, float]:
    """Eqs. 1b and 1c solved numerically for u(c) = c^(1 - gamma) / (1 - gamma)."""

    def later(c1: float) -> float:
        return big_r * (1.0 - t * c1) / (1.0 - t)  # Eq. 1c

    c1 = float(brentq(lambda c: c ** -gamma - rho * big_r * later(c) ** -gamma, 1e-9, 1.0 / t - 1e-9))
    return c1, later(c1)


@pytest.mark.parametrize(("big_r", "t", "gamma", "rho"), [
    (2.0, 0.25, 2.0, 1.0), (1.5, 0.5, 3.0, 0.9), (3.0, 0.1, 1.2, 0.5), (1.1, 0.75, 8.0, 1.0)])
def test_good_equilibrium_pays_the_optimal_consumptions(big_r: float, t: float, gamma: float, rho: float) -> None:
    """Sec. II and footnote 6: with r1 = c1* and f = t, V1 = c1* and V2 = c2*."""
    c1, c2 = optimum(big_r, t, gamma, rho)
    # the properties the source proves for the optimum (after Eq. 1)
    assert 1.0 < c1 < c2 < big_r
    assert an.demand_deposit_optimal_sharing_crra(big_r, t, gamma, rho) == pytest.approx((c1, c2), rel=1e-9)
    r = simulate("PM-253", seed=3, N=2000, R=big_r, r1=c1, t=t, a=t)
    s = r.scalars
    assert r.stop_reason == "absorbed" and s["equilibrium"] == 1 and s["run"] == 0
    assert s["withdrawal_share"] == t and s["paid_share"] == t and s["refused_share"] == 0.0
    assert s["impatient_consumption"] == pytest.approx(c1, rel=1e-12)
    assert s["period2_payoff"] == pytest.approx(c2, rel=1e-9)
    assert s["patient_consumption"] == pytest.approx(c2, rel=1e-9)
    # every impatient depositor was paid r1 in period 1 and every patient one c2* in period 2
    kind, first, second = (r.events[k] for k in ("depositor_type", "depositor_paid_period_1",
                                                 "depositor_paid_period_2"))
    assert np.all(first[kind == 1] == c1) and np.all(first[kind == 2] == 0.0)
    assert np.allclose(second[kind == 2], c2, rtol=1e-9) and np.all(second[kind == 1] == 0.0)
    # the resource constraint, Eq. 1c
    assert t * s["impatient_consumption"] + (1 - t) * s["patient_consumption"] / big_r == pytest.approx(1.0)


def test_run_equilibrium_pays_one_on_average_and_exists_for_every_promise_above_one() -> None:
    """Sec. II: 'For all r1 > 1, runs are an equilibrium'; in the run 'everyone
    receives a risky return that has a mean one'; r1 = 1 has no run and mimics
    holding the asset directly (1 early, R late)."""
    n, big_r, t = 1000, 2.0, 0.25
    for r1 in (1.001, 1.25, 1.6, 2.0, 2.5, 4.0):  # also above R
        r = simulate("PM-253", seed=1, N=n, R=big_r, r1=r1, t=t, a=1.0)
        s = r.scalars
        assert s["run"] == 1 and s["equilibrium"] == 1 and s["withdrawal_share"] == 1.0
        assert s["bank_exhausted"] == 1 and s["suspended"] == 0
        served = int(np.floor(n / r1))
        assert s["paid_share"] == served / n
        got = r.events["depositor_paid_period_1"] + r.events["depositor_paid_period_2"]
        # risky: r1 for those served, (next to) nothing for the others; with n finite the
        # bank keeps less than one payment, which earns R
        left = n - served * r1
        assert np.count_nonzero(got == r1) == served and left < r1
        assert got[got != r1].max(initial=0.0) <= big_r * left / (n - served) + 1e-12
        assert 1.0 - 1e-12 <= got.mean() <= 1.0 + (big_r - 1.0) * r1 / n
        assert s["goods_per_depositor"] == pytest.approx(got.mean())
        # the chance of being served is the same for everybody, so each depositor's expected
        # payment in period 1 is r1 * served / n <= 1: no better than holding the asset
        # directly, which pays 1 for certain to the impatient and R to the patient
        assert r1 * s["paid_share"] <= 1.0 < big_r
        assert s["patient_consumption"] < big_r
    exact = simulate("PM-253", seed=1, N=n, R=big_r, r1=1.25, t=t, a=1.0)
    assert exact.scalars["goods_per_depositor"] == 1.0 and exact.scalars["period2_payoff"] == 0.0
    for a in (0.0, 0.25, 0.9, 1.0):
        s = simulate("PM-253", seed=1, N=n, R=big_r, r1=1.0, t=t, a=a).scalars
        assert s["run"] == 0 and s["withdrawal_share"] == t
        assert s["impatient_consumption"] == 1.0 and s["patient_consumption"] == pytest.approx(big_r)


def test_outcome_follows_the_anticipation_as_the_payoffs_of_the_source_require() -> None:
    """For a grid of contracts and anticipations: the final profile is an
    equilibrium by Eqs. 2 and 3 (nobody gains by changing his choice), and when
    both equilibria exist the run occurs exactly when the anticipated share is
    above (R - r1) / (r1 (R - 1)), the point where r1 = V2 (Sec. III)."""
    n = 400
    seen = set()
    for big_r, r1, t, a in itertools.product((1.2, 2.0, 5.0), (1.05, 1.3, 1.9, 3.0), (0.1, 0.25, 0.5, 0.8),
                                             np.linspace(0.0, 1.0, 21)):
        s = simulate("PM-253", seed=2, N=n, R=big_r, r1=r1, t=t, a=float(a)).scalars
        assert s["equilibrium"] == 1 and s["rounds"] <= 2
        f = s["withdrawal_share"]
        assert f in (t, 1.0)
        if s["run"]:
            # waiting pays (next to) nothing; a place in the line pays r1 with positive probability
            assert f == 1.0 and s["paid_share"] > 0.0 and s["period2_payoff"] < r1
            assert v2(min(f, 1 - 1e-12), r1, big_r) == 0.0
        else:
            # everybody who withdraws is paid, and waiting pays at least the promise
            assert f == t and s["refused_share"] == 0.0
            assert s["period2_payoff"] == pytest.approx(v2(t, r1, big_r)) and v2(t, r1, big_r) >= r1
        threshold = (big_r - r1) / (r1 * (big_r - 1.0))
        good_exists, run_exists = v2(t, r1, big_r) >= r1, r1 > 1.0
        assert good_exists == (t <= threshold + 1e-15)
        if good_exists and run_exists and abs(a - threshold) > 1e-9:
            assert bool(s["run"]) == (a > threshold)
            seen.add(bool(s["run"]))
        elif not good_exists:
            assert s["run"] == 1
        assert an.demand_deposit_equilibria(r1, big_r, t) == tuple(
            x for x, ok in ((t, good_exists), (1.0, run_exists)) if ok)
        assert an.demand_deposit_run_threshold(r1, big_r) == pytest.approx(max(threshold, 0.0))
    assert seen == {True, False}


def test_suspension_between_t_and_the_bound_leaves_one_equilibrium() -> None:
    """Sec. III: with r1 = c1* and any suspension point in
    [t, (R - r1) / (r1 (R - 1))] no patient depositor withdraws whatever he
    anticipates, and the outcome is the optimum.  Above the bound a run is an
    equilibrium again."""
    n, big_r, t = 2000, 2.0, 0.25
    c1, c2 = optimum(big_r, t, 2.0, 1.0)
    bound = (big_r - c1) / (c1 * (big_r - 1.0))
    assert t < bound < 1.0 / c1
    for f_hat in np.linspace(t, bound, 7):
        for a in np.linspace(0.0, 1.0, 11):
            s = simulate("PM-253", seed=4, N=n, R=big_r, r1=c1, t=t, f_hat=float(f_hat), a=float(a)).scalars
            assert s["run"] == 0 and s["withdrawal_share"] == t and s["suspended"] == 0
            assert s["impatient_consumption"] == pytest.approx(c1) and s["period2_payoff"] == pytest.approx(c2)
        assert an.demand_deposit_equilibria(c1, big_r, t, float(f_hat)) == (t,)
        # the source's reason: for every f, V2 under suspension exceeds r1 (its redefined V2, Sec. III)
        for f in np.linspace(0.0, 0.999, 50):
            assert max(v2(f, c1, big_r), v2(float(f_hat), c1, big_r)) >= c1 * (1 - 1e-12)
    f_hat = 0.5 * (bound + 1.0 / c1)  # above the bound, and the bank can still pay everyone served
    s = simulate("PM-253", seed=4, N=n, R=big_r, r1=c1, t=t, f_hat=f_hat, a=1.0).scalars
    assert s["run"] == 1 and s["suspended"] == 1 and s["bank_exhausted"] == 0
    assert s["paid_share"] == np.ceil(f_hat * n) / n
    assert s["period2_payoff"] == pytest.approx(v2(s["paid_share"], c1, big_r)) and s["period2_payoff"] < c1
    assert simulate("PM-253", seed=4, N=n, R=big_r, r1=c1, t=t, f_hat=f_hat, a=t).scalars["run"] == 0
    # suspension below t turns impatient depositors away without any run (Sec. IV describes this cost)
    s = simulate("PM-253", seed=4, N=n, R=big_r, r1=c1, t=t, f_hat=0.2, a=t).scalars
    assert s["run"] == 0 and s["suspended"] == 1 and s["impatient_unpaid_share"] == pytest.approx(0.2)


def test_everybody_withdrawing_from_a_promise_of_two_leaves_claims_of_one_unpaid() -> None:
    """Sec. V: 'if every deposit of one dollar were withdrawn at T = 1
    (implying f = 1) and r1 = 2 were promised, a tax of at least one per capita
    would need to be raised because totally liquidating the bank's assets will
    raise at most one per capita'."""
    for big_r in (2.5, 4.0):
        s = simulate("PM-253", seed=0, N=1000, R=big_r, r1=2.0, t=0.25, a=1.0).scalars
        assert s["withdrawal_share"] == 1.0 and s["liquidated_share"] == 1.0
        assert s["refused_claims"] == 1.0 and s["paid_share"] == 0.5 and s["goods_per_depositor"] == 1.0


def test_places_in_the_line_are_random() -> None:
    """'Withdrawal tenders are served sequentially in random order': in a run
    the number of impatient depositors among those served is hypergeometric."""
    n, r1, t, runs = 1000, 1.25, 0.25, 200
    served, impatient = 800, 250
    counts = []
    for seed in range(runs):
        r = simulate("PM-253", seed=seed, N=n, R=2.0, r1=r1, t=t, a=1.0)
        paid = r.events["depositor_paid_period_1"] > 0
        place = r.events["depositor_place_in_line"]
        assert paid.sum() == served and np.array_equal(np.sort(place), np.arange(n))
        assert np.array_equal(paid, place < served)
        counts.append(int(np.count_nonzero(paid & (r.events["depositor_type"] == 1))))
    mean = impatient * served / n
    var = impatient * (served / n) * (1 - served / n) * (n - impatient) / (n - 1)
    # 4 standard errors of the mean of 200 draws; the variance within a factor fixed by a chi-square bound
    assert abs(np.mean(counts) - mean) < 4.0 * np.sqrt(var / runs)
    assert 0.7 * var < np.var(counts, ddof=1) < 1.4 * var
    again = simulate("PM-253", seed=7, N=n, R=2.0, r1=r1, t=t, a=1.0)
    same = simulate("PM-253", seed=7, N=n, R=2.0, r1=r1, t=t, a=1.0)
    assert np.array_equal(again.events["depositor_place_in_line"], same.events["depositor_place_in_line"])
