"""Verification of PM-457, the superposition of ON/OFF sources with
heavy-tailed periods (Willinger, Taqqu, Sherman and Wilson, SIGCOMM '95,
the conference version of IEEE/ACM Trans. Networking, 1997)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import zeta

from unde import simulate
from unde.analytic_onoff import (
    onoff_block_variance,
    onoff_covariance,
    onoff_hurst,
    onoff_mean_period,
    onoff_sigma2_limit,
    onoff_sigma2_printed,
    onoff_tail,
)
from unde.engines.e5_onoff import OnOffAggregationEngine, _delay_table
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-457")


def _params(**kw: float) -> dict[str, Any]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def _scale_hurst(alpha: float, b: int, levels: int = 6) -> float:
    """H read off the exact variance-time curve at blocks of b, 2b, ..., 2^(levels-1) b."""
    ms = 2.0 ** np.arange(levels)
    v = [onoff_block_variance(int(b * m), alpha) / m**2 for m in ms]
    return float(1 + np.polyfit(np.log(ms), np.log(v), 1)[0] / 2)


def test_period_laws() -> None:
    """Eq. (1): the period lengths have P(U > u) ~ c u^(-alpha) (here exactly
    (u + 1)^(-alpha), c = 1) with finite mean E(U) = zeta(alpha) for
    1 < alpha < 2; the first period ends at S_0 with P(S_0 = u) =
    P(U >= u + 1) / E(U) (Sec. II)."""
    e = OnOffAggregationEngine()
    rng = np.random.default_rng(0)
    a = 1.2
    n = 400_000
    u = e._periods(rng, n, a)
    for x in (1, 3, 10, 100, 1000):  # within 4 binomial standard errors
        p = float(onoff_tail(x, a))
        assert abs(np.mean(u > x) - p) < 4 * np.sqrt(p * (1 - p) / n)
    assert abs(onoff_mean_period(a) - zeta(a)) < 1e-12 and np.isfinite(onoff_mean_period(1.01))
    s0 = e._first(rng, n, a, _delay_table(a)) - 1
    for k in (0, 1, 2, 5):
        p = float(onoff_tail(k, a)) / onoff_mean_period(a)
        assert abs(np.mean(s0 == k) - p) < 4 * np.sqrt(p * (1 - p) / n)
    for k in (10, 100, 1000, 10**6):  # the last lies beyond the exact table
        p = 4 * float(onoff_covariance(k, a))
        assert abs(np.mean(s0 >= k) - p) < 4 * np.sqrt(p * (1 - p) / n)


def test_stationary_from_the_start() -> None:
    """With S_0 drawn as in Sec. II the reward sequence is stationary: the
    first block and a later one have the same mean bM/2 and the same
    variance, which is M (b/4 + 2 sum (b - k) r(k)) with r(k) = P(S_0 >= k)/4."""
    first, later = [], []
    for seed in range(250):
        r = simulate(M, None, _params(M=20, b=50), seed=seed, max_steps=3)
        load = r.series["block load"]
        first.append(load[1])
        later.append(load[3])
    want = onoff_block_variance(50, 1.2, 20)
    for x in (first, later):
        assert abs(np.mean(x) - 500) < 4 * np.sqrt(want / len(x))
        assert abs(np.var(x) / want - 1) < 0.2


def test_block_variance_matches_the_covariance() -> None:
    """The exact block variance is the double sum of r(k): checked against a
    direct sum over all slot pairs, and the engine reports the lag-1
    correlation of blocks, (V(2b) - 2V(b)) / (2V(b))."""
    a, b = 1.4, 40
    r = np.asarray(onoff_covariance(np.arange(b), a))
    i, j = np.meshgrid(np.arange(b), np.arange(b))
    assert abs(onoff_block_variance(b, a) - float(r[np.abs(i - j)].sum())) < 1e-9
    assert abs(r[0] - 0.25) < 1e-12  # one slot: Var(W) = 1/4
    s = simulate(M, None, _params(M=10, b=b, alpha=a), seed=1, max_steps=2).scalars
    v1, v2 = onoff_block_variance(b, a, 10), onoff_block_variance(2 * b, a, 10)
    assert abs(s["block_variance"] - v1) < 1e-9
    assert abs(s["block_autocorrelation_1"] - (v2 - 2 * v1) / (2 * v1)) < 1e-12


def test_theorem_1_scaling() -> None:
    """Theorem 1: Var(W*_(M,b)) grows as b^(2H) M sigma^2 with H = (3 - alpha)/2.
    The exact variance of the idealized model converges to the limit implied
    by its own covariance, which is four times the sigma^2 the copy prints
    (a known gap, logged in REGISTRY_ISSUES)."""
    for a in (1.2, 1.5):
        h = onoff_hurst(a)
        ratio = onoff_block_variance(100_000, a, 3) / (3 * 100_000 ** (2 * h))
        assert abs(ratio / onoff_sigma2_limit(a) - 1) < 0.01
        assert abs(onoff_sigma2_limit(a) / onoff_sigma2_printed(a) - 4) < 1e-12
    assert onoff_hurst(1.2) == 0.9  # Sec. III: H = 0.90 for alpha = 1.20


def test_hurst_from_alpha() -> None:
    """H = (3 - alpha)/2 (Theorem 1): the exact variance-time curve reaches it
    as b grows, and simulated traces at alpha = 1.2, 1.5 and 1.8 give the
    H of that curve at their own scale, decreasing with alpha."""
    for a in (1.2, 1.5, 1.8):
        assert abs(_scale_hurst(a, 20_000) - onoff_hurst(a)) < 0.015
    got = []
    for a in (1.2, 1.5, 1.8):
        hs = [simulate(M, None, _params(M=200, b=10, alpha=a), seed=s, max_steps=8192).scalars["sample_hurst"]
              for s in range(4)]
        got.append(float(np.mean(hs)))
        assert abs(got[-1] - _scale_hurst(a, 10)) < 0.05
        assert got[-1] > 0.6
    assert got[0] > got[1] > got[2]


def test_finite_variance_periods_give_white_noise() -> None:
    """When the periods have finite variance (alpha > 2) the aggregate is
    white noise on large scales, H = 1/2 (Sec. II, after Theorem 1)."""
    assert onoff_hurst(2.5) == 0.5
    assert abs(_scale_hurst(2.5, 20_000) - 0.5) < 0.005
    hs = [simulate(M, None, _params(M=200, b=10, alpha=2.5), seed=s, max_steps=8192).scalars["sample_hurst"]
          for s in range(4)]
    assert abs(float(np.mean(hs)) - _scale_hurst(2.5, 10)) < 0.03
    assert float(np.mean(hs)) < 0.6


def test_alternating_periods_same_hurst() -> None:
    """Whether ON/OFF periods alternate strictly or are i.i.d. is not
    essential (Sec. II); Fig. 7 uses alternating periods with alpha = 1.2,
    M = 500.  The alternating trace keeps the load's mean bM/2 and an H
    close to the idealized one."""
    hs, means = [], []
    for s in range(4):
        r = simulate(M, None, _params(M=500, b=10), seed=s, max_steps=8192, variant="alternating")
        hs.append(r.scalars["sample_hurst"])
        means.append(r.scalars["sample_mean_load"])
    assert abs(float(np.mean(hs)) - _scale_hurst(1.2, 10)) < 0.06
    assert abs(float(np.mean(means)) / 2500 - 1) < 0.02
