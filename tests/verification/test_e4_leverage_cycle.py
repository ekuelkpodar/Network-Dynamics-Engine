"""Verification of PM-252 Leverage cycle (engine E4, no network).

Source: C. Aymanns and J. D. Farmer, "The dynamics of the leverage cycle",
arXiv:1407.5305v2: the variable equity model of its Sec. 4.2 (one bank, one
noise trader, one asset).

Values "read from Fig. 5" were read from the figure files of the preprint
(the panels titled "Example path, α: 0.1, δ: 0.1" and "Full path for
T = 5000"); the axes have a tick every 1 or 2 units, so a reading is good to
about 0.3.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from unde import analytic, models, simulate

W_B, N0, E0, LAMBDA0, XI, RHO, ALPHA, DELTA = 0.05, 0.1, 10.0, 5.0, 1.2, 0.9, 0.1, 0.1


def test_defaults_are_those_of_the_source() -> None:
    got = {p.name: p.default for p in models.get("PM-252").params}
    assert got == {"alpha": ALPHA, "delta": DELTA, "b": -0.5, "sigma0": 0.0, "E0": E0,
                   "lambda0": LAMBDA0, "w_B": W_B, "n0": N0, "xi": XI, "rho": RHO, "eta": 0.01,
                   "theta": 0.0, "rho_alpha": 0.5, "delta_alpha": 0.2, "variance0": 0.0004}


def test_first_step_by_hand() -> None:
    """Two steps without noise, every number by hand from the equations of
    the source's Sec. 4.2 with the values of its Table 2."""
    res = simulate("PM-252", eta=0.0, max_steps=2)
    p, lev = res.series["price"], res.series["target leverage"]
    var, n, eq = res.series["perceived variance"], res.series["share owned by the bank"], res.series["bank equity"]
    # start: assets λ0 E0 = 50 = n0 p / w_B, so p = 25; liabilities 40
    assert p[0] == pytest.approx(25.0) and eq[0] == pytest.approx(10.0)
    assert p[0] == analytic.leverage_cycle_initial_price(LAMBDA0, E0, W_B, N0)
    # step 1: variance 0.0004 gives a target of 0.1 / 0.02 = 5 = A / E: nothing to adjust
    assert lev[0] == pytest.approx(5.0)
    cash_bank = 0.95 * 50.0                       # (1 - w_B) n p / w_B
    cash_noise = 0.5 * 0.9 * 25.0 / 0.5           # (1 - w_N)(1 - n) p / w_N with w_N = 0.5
    p1 = (0.05 * cash_bank + 0.5 * cash_noise) / (1 - 0.05 * 0.1 - 0.9 * 0.5)
    assert p1 == pytest.approx(25.0) and p[1] == pytest.approx(p1, rel=1e-13)
    assert var[1] == pytest.approx(0.9 * 0.0004)  # no price change yet
    assert n[1] == pytest.approx(0.1) and eq[1] == pytest.approx(10.0)
    # step 2: the smaller variance raises the target; the bank borrows dB and buys
    lev1 = 0.1 / math.sqrt(0.00036)
    assert lev[1] == pytest.approx(lev1, rel=1e-13)
    d_b = lev1 * 10.0 - 50.0
    p2 = (0.05 * (cash_bank + d_b) + 0.5 * cash_noise) / 0.545
    assert p[2] == pytest.approx(p2, rel=1e-13) and p2 == pytest.approx(25.2481, abs=1e-4)
    n2 = 0.05 * (0.1 * p2 + cash_bank + d_b) / p2
    assert n[2] == pytest.approx(n2, rel=1e-13)
    # liabilities 40 + dB; equity = n p / w_B - L
    assert eq[2] == pytest.approx(n2 * p2 / 0.05 - (40.0 + d_b), rel=1e-12)
    assert var[2] == pytest.approx(0.9 * 0.00036)  # ln(p1 / p0) = 0


def test_every_step_clears_the_market_of_the_full_model() -> None:
    """Each step of a noisy run solves the market-clearing condition of the
    source's multi-asset model (Sec. 2.4) for one bank and one noise trader:
    p' = w_B (c_B + n p' + dB) + w_N' (c_N + (1 - n) p'), the bank ends with
    n' p' = w_B (c_B + n p' + dB), the noise trader with the rest, and the
    bank's equity follows the budget constraint E' = c_B + n p' - L (Sec. 2.1.1).
    The quantities are rebuilt here from the recorded series alone."""
    res = simulate("PM-252", seed=11, max_steps=400)
    p, lev = res.series["price"], res.series["target leverage"]
    var, n, eq = res.series["perceived variance"], res.series["share owned by the bank"], res.series["bank equity"]
    w = res.series["noise trader weight"]
    assert np.all(res.series["riskiness"] == ALPHA)          # no policy rule
    assert np.ptp(w) > 0.01                                   # the noise is on
    for t in range(400):
        assets = n[t] * p[t] / W_B
        debt = assets - eq[t]
        assert lev[t] == pytest.approx(ALPHA / math.sqrt(var[t]), rel=1e-12)
        d_b = lev[t] * eq[t] - assets
        moved = XI * (E0 - eq[t])
        c_bank = (1 - W_B) * assets + moved
        c_noise = (1 - w[t]) * (1 - n[t]) * p[t] / w[t] - moved
        bank_wants = W_B * (c_bank + n[t] * p[t + 1] + d_b)
        noise_wants = w[t + 1] * (c_noise + (1 - n[t]) * p[t + 1])
        assert p[t + 1] == pytest.approx(bank_wants + noise_wants, rel=1e-10)
        assert n[t + 1] * p[t + 1] == pytest.approx(bank_wants, rel=1e-10)
        assert (1 - n[t + 1]) * p[t + 1] == pytest.approx(noise_wants, rel=1e-9)
        assert eq[t + 1] == pytest.approx(c_bank + n[t] * p[t + 1] - debt, rel=1e-9)
        assert p[t + 1] == pytest.approx(
            analytic.leverage_cycle_market_price(W_B, c_bank, n[t], d_b, w[t + 1], c_noise), rel=1e-12)
        back = p[t - 1] if t else p[0]
        assert var[t + 1] == pytest.approx((1 - DELTA) * var[t] + DELTA * math.log(p[t] / back) ** 2,
                                           rel=1e-10, abs=1e-18)
        # the noise trader's weight reverts to 0.5 at the rate ρ, up to the noise term
        assert abs(w[t + 1] - w[t] - w[t] * (0.5 - w[t]) * RHO) < 6 * 0.01 * w[t]


def _peaks(x: np.ndarray) -> np.ndarray:
    """Indices of the tops of the cycles: local maxima within 10% of the highest value."""
    top = (x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]) & (x[1:-1] > 0.9 * x.max())
    return np.flatnonzero(top) + 1


def test_deterministic_cycle_of_figure_5() -> None:
    """Fig. 5, top row (noise trader's weight fixed, α = 0.1, δ = 0.1,
    T = 5000): the price cycles between about 21.4 and 34.4, the leverage
    between about 1.4 and 14.3, with a slow rise and a sudden fall; the 500
    steps shown hold tops near t = 55, 130, 205, 280, 350, 425, about 74
    steps apart."""
    res = simulate("PM-252", eta=0.0)
    assert res.stop_reason == "step-limit" and res.scalars["steps"] == 5000
    p, lev = res.series["price"][1000:], res.series["target leverage"][1000:]
    assert p.min() == pytest.approx(21.4, abs=0.3) and p.max() == pytest.approx(34.4, abs=0.3)
    assert lev.min() == pytest.approx(1.4, abs=0.3) and lev.max() == pytest.approx(14.3, abs=0.3)
    period = float(np.diff(_peaks(p)).mean())
    assert period == pytest.approx(74.0, abs=3.0)
    # slow rise, sudden fall: most steps go up, and the largest fall is far larger than the largest rise
    steps = np.diff(p)
    assert np.mean(steps > 0) > 0.8 and -steps.min() > 5 * steps.max()
    # price against leverage (middle panel): the points lie along the line from
    # (1.4, 21.4) to (14.3, 34.4), slope about 1.0, with small loops off it
    slope = float(np.polyfit(lev, p, 1)[0])
    assert slope == pytest.approx((34.4 - 21.4) / (14.3 - 1.4), abs=0.1)
    assert np.corrcoef(p, lev)[0, 1] > 0.95
    # the cycle does not depend on the starting variance, which the source does not give
    other = simulate("PM-252", eta=0.0, variance0=0.001).series["price"][1000:]
    assert other.min() == pytest.approx(p.min(), abs=0.01) and other.max() == pytest.approx(p.max(), abs=0.01)
    assert res.scalars["price_variation"] == pytest.approx(p.std() / p.mean(), rel=0.02)


def test_stochastic_ranges_of_figure_5() -> None:
    """Fig. 5, bottom row (the noise trader's weight follows its random
    process, T = 5000): the cloud of the 'full path' panel runs from about
    21.5 to 28.7 in price and from about 2.2 to 8.3 in leverage.  The figure is
    one run; the extremes of a run vary with the seed, so each value read from
    the figure must lie within the range that 20 runs span, widened by the
    reading accuracy of 0.3.  Leverage cycles are damped but present: price
    and leverage stay strongly correlated."""
    lows, highs, lev_lows, lev_highs, corr = [], [], [], [], []
    for seed in range(20):
        res = simulate("PM-252", seed=seed)
        p, lev = res.series["price"], res.series["target leverage"]
        lows.append(p.min())
        highs.append(p.max())
        lev_lows.append(lev.min())
        lev_highs.append(lev.max())
        corr.append(np.corrcoef(p, lev)[0, 1])
    for read, runs in ((21.5, lows), (28.7, highs), (2.2, lev_lows), (8.3, lev_highs)):
        assert min(runs) - 0.3 <= read <= max(runs) + 0.3, (read, min(runs), max(runs))
    # the spread across seeds is small against the gap to the deterministic cycle (34.4 and 14.3)
    assert max(highs) < 31.0 and max(lev_highs) < 10.5
    assert min(corr) > 0.6


def test_leverage_cap_and_policy_rule() -> None:
    """Sec. 4.2.4: with σ0 > 0 the leverage cannot exceed λ_m = α σ0^b, the
    observed maximum is 'always less than or equal to λ_m', the variation of
    the price grows with λ_m and saturates once λ_m is above what the bank
    would choose anyway (α = 0.2, δ = 0.1, b = -0.5, stochastic case).
    Sec. 4.2.3: the policy rule with θ = 0 leaves the riskiness fixed; with
    α0 = 0.5, δ_α = 0.2, θ = 3 (Fig. 9) it lowers the amplitude of the cycle."""
    variation = {}
    for cap in (2.0, 5.0, 20.0, 200.0, 2000.0):
        runs = [simulate("PM-252", seed=s, alpha=0.2, sigma0=(0.2 / cap) ** 2) for s in range(4)]
        assert all(r.series["target leverage"].max() <= cap for r in runs)
        assert all(r.scalars["highest_leverage"] <= cap for r in runs)
        variation[cap] = float(np.mean([r.scalars["price_variation"] for r in runs]))
    assert variation[20.0] > 2 * variation[2.0]
    assert variation[2000.0] == pytest.approx(variation[200.0], rel=0.1)
    assert analytic.leverage_cycle_target(0.2, 0.0, -0.5, (0.2 / 5.0) ** 2) == pytest.approx(5.0)

    free = [simulate("PM-252", seed=s, alpha=0.5) for s in range(6)]
    ruled = [simulate("PM-252", seed=s, alpha=0.5, theta=3.0, delta_alpha=0.2) for s in range(6)]
    assert all(np.all(r.series["riskiness"] == 0.5) for r in free)
    assert all(np.ptp(r.series["riskiness"]) > 0 for r in ruled)
    cv_free = np.array([r.scalars["price_variation"] for r in free])
    cv_ruled = np.array([r.scalars["price_variation"] for r in ruled])
    # every one of six runs: the paired difference has the same sign in all
    assert np.all(cv_ruled < 0.85 * cv_free)
    # Fig. 9, left panel (500 steps of one run): price about 27 to 48, leverage about 6 to 28
    hi = [r.series["price"].max() for r in free]
    lev_hi = [r.series["target leverage"].max() for r in free]
    assert 44.0 < np.mean(hi) < 54.0 and 24.0 < np.mean(lev_hi) < 32.0
    # the riskiness returns to its level: its mean under the rule stays at α0
    assert np.mean([r.series["riskiness"].mean() for r in ruled]) == pytest.approx(0.5, abs=0.01)


def test_bankruptcy_and_instability_end_the_run() -> None:
    """Sec. 4.2.2 (no noise, δ = 0.1): as the riskiness grows the run goes from
    cycles to bankruptcy ('equity of the bank falls below zero') to unstable
    ('price exceeds the maximum floating point number'); with b = 0.5 and a low
    riskiness 'the system goes to a fixed point as is indicated by the vanishing
    coefficient of variation', and counter-cyclical leverage widens the range
    of riskiness without bankruptcy."""
    cycles = simulate("PM-252", eta=0.0, alpha=0.5)
    assert cycles.stop_reason == "step-limit" and cycles.scalars["bankrupt"] == 0
    assert cycles.scalars["price_variation"] > 0.1
    broke = simulate("PM-252", eta=0.0, alpha=10.0)
    assert broke.stop_reason == "absorbed" and broke.scalars["bankrupt"] == 1
    assert broke.scalars["bank_equity"] <= 0.0 and broke.scalars["unstable"] == 0
    wild = simulate("PM-252", eta=0.0, alpha=300.0)
    assert wild.stop_reason == "absorbed" and wild.scalars["unstable"] == 1
    assert wild.scalars["steps"] < 5000
    for alpha in (0.5, 10.0):
        calm = simulate("PM-252", eta=0.0, alpha=alpha, b=0.5)
        assert calm.stop_reason == "step-limit" and calm.scalars["price_variation"] < 1e-6
    # constant leverage (b = 0): the target is α whatever the risk, and the price settles
    flat = simulate("PM-252", eta=0.0, alpha=5.0, b=0.0)
    assert np.all(flat.series["target leverage"] == 5.0) and flat.scalars["price_variation"] < 1e-9
