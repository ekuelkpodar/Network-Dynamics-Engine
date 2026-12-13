"""Verification of PM-257 Kinetic wealth exchange (pair-exchange rule of engine E1).

Source: Dragulescu, Yakovenko, 'Statistical mechanics of money', Eur. Phys. J.
B 17, 723 (2000), read as arXiv:cond-mat/0001432v4.  Sec. VII states the rule
with saving λ: [m_i, m_j] -> [λ m_i + ε(1-λ)(m_i+m_j), λ m_j + (1-ε)(1-λ)(m_i+m_j)],
ε uniform on [0, 1]; Sec. II gives the stationary law without saving,
P(m) = exp(-m/T)/T with T the mean money per agent.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from unde import analytic, ensemble, simulate
from unde.engines.e1_exchange import gini, trade


@pytest.mark.parametrize(("mi", "mj", "eps", "lam"), [
    (3.0, 5.0, 0.25, 0.0), (10.0, 0.0, 0.9, 0.4), (1.5, 7.25, 0.0, 0.8), (2.0, 2.0, 0.5, 0.3),
])
def test_one_trade_is_the_rule_of_sec_vii(mi: float, mj: float, eps: float, lam: float) -> None:
    """The kernel's trade against the two expressions printed in the source."""
    m = np.array([mi, 99.0, mj])
    trade(m, 0, 2, eps, lam)
    assert m[0] == pytest.approx(lam * mi + eps * (1 - lam) * (mi + mj), rel=1e-14, abs=1e-14)
    assert m[2] == pytest.approx(lam * mj + (1 - eps) * (1 - lam) * (mi + mj), rel=1e-14, abs=1e-14)
    assert m[1] == 99.0 and m.min() >= 0.0


@pytest.mark.parametrize("saving", [0.0, 0.5, 0.9])
def test_money_is_conserved_and_never_negative(saving: float) -> None:
    r = simulate("PM-257", params={"saving": saving, "agents": 200, "money_per_agent": 7.0}, seed=3)
    assert r.scalars["total"] == pytest.approx(200 * 7.0, rel=1e-11)
    assert r.scalars["smallest_holding"] >= 0.0 and r.scalars["trades"] == 800 * 200
    assert r.series["spread (standard deviation / mean)"][0] == 0.0  # everyone starts with the same


def test_without_saving_the_distribution_is_boltzmann_gibbs() -> None:
    """Sec. II: P(m) = exp(-m/T)/T.  Pooled over the late part of 40 runs with
    N = 500: the Gini coefficient is 1/2 and the share below half the mean is
    1 - exp(-1/2), up to finite-N corrections of order 1/N that are known
    exactly (money uniform over all ways of sharing the total: one agent's
    share of the total is Beta(1, N-1)), and the squared spread is (N-1)/(N+1)."""
    n = 500
    e = ensemble("PM-257", n=40, seed=5, params={"agents": n})
    for name, exact in (("late_mean_squared_spread", (n - 1) / (n + 1)),
                        ("late_mean_gini", (n - 1) / (2 * n)),
                        ("late_mean_share_below_half_mean", 1 - (1 - 0.5 / n) ** (n - 1))):
        x = e.scalars[name]
        err = float(x.std(ddof=1) / math.sqrt(x.size))
        assert abs(float(x.mean()) - exact) < 5 * err, (name, float(x.mean()), exact, err)
        assert err < 0.01 * exact
    assert analytic.wealth_exponential_share_below(0.5) == pytest.approx(
        1 - (1 - 0.5 / n) ** (n - 1), abs=1e-3)  # the two differ by about 1/(2N)

    # one run, the holdings themselves: a Kolmogorov-Smirnov test against the exponential law
    from scipy.stats import kstest

    r = simulate("PM-257", seed=8, params={"agents": 5000, "money_per_agent": 2.0}, max_steps=200)
    assert kstest(r.node["holding"], "expon", args=(0, 2.0)).pvalue > 0.001


@pytest.mark.parametrize(("saving", "agents"), [(0.0, 2), (0.6, 2), (0.3, 3), (0.5, 50), (0.9, 500)])
def test_stationary_variance_matches_the_exact_value(saving: float, agents: int) -> None:
    """The stationary variance of an agent's money has a closed form for every
    N and λ (unde.analytic.wealth_stationary_variance; an exact moment
    calculation, checked here independently for N = 2, where one agent's money
    is an autoregression m' = λ m + ε (1-λ) M with variance (1-λ) M²/(12 (1+λ)))."""
    exact = analytic.wealth_stationary_variance(saving, agents)
    if agents == 2:
        total_sq = 4.0  # M² in units of the squared mean
        assert exact == pytest.approx((1 - saving) * total_sq / (12 * (1 + saving)), rel=1e-13)
    # long runs for small N (few agents per sample), the default length otherwise
    steps = 800 if agents >= 50 else 6_000
    e = ensemble("PM-257", n=30, seed=17, params={"saving": saving, "agents": agents}, max_steps=steps)
    x = e.scalars["late_mean_squared_spread"]
    err = float(x.std(ddof=1) / math.sqrt(x.size))
    assert abs(float(x.mean()) - exact) < 5 * err, (float(x.mean()), exact, err)
    assert err < 0.03 * exact


def test_with_saving_the_low_end_empties_as_the_source_states() -> None:
    """Sec. VII: for λ ≠ 0 the stationary distribution is not exponential and
    'drops to zero at the low end'.  With λ = 0.5 fewer than a tenth as many
    agents hold under a tenth of the mean as in the exponential law (9.5%)."""
    r = simulate("PM-257", seed=2, params={"saving": 0.5, "agents": 5000}, max_steps=200)
    low = float(np.mean(r.node["holding"] < 0.1 * 1000.0))
    assert low < 0.1 * analytic.wealth_exponential_share_below(0.1)
    assert r.scalars["gini"] < 0.35


def test_gini_of_known_cases() -> None:
    assert gini(np.full(10, 3.0)) == pytest.approx(0.0, abs=1e-15)
    assert gini(np.array([0.0, 0.0, 0.0, 8.0])) == pytest.approx(0.75)
