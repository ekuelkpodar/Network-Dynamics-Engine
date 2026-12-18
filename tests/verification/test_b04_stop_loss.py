"""Verification of PM-480, Osler's stop-loss price cascades (FRBNY Staff
Report 150, 2002; J. Int. Money Finance 24, 219-241, 2005)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from unde import simulate
from unde.analytic_stop_loss import (
    osler_crossing_moves,
    osler_kurtosis,
    osler_net_flow,
    osler_shares,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-480")
SEEDS = range(4)


def _runs(variant: str | None, **params: float) -> list[dict[str, Any]]:
    return [simulate(M, None, params, seed=s, variant=variant, max_steps=6000).scalars for s in SEEDS]


def test_clustering_shares_of_section_one() -> None:
    """Sec. I.A and Table III: almost 10% of orders at endings 00, about 3%
    at each other ending in 0 and 2% at each ending in 5; executed stop-loss
    buys 14.3% at 01-10 against 6.9% at 90-99, and 3.8% at 00 against 9.9%
    for take-profits; stop-loss sells mirror the buys below round numbers."""
    tp = osler_shares("take-profit")
    assert tp.sum() == pytest.approx(1.0) and tp[0] == pytest.approx(0.10)
    assert tp[[10, 20, 70]] == pytest.approx(0.03) and tp[[5, 35, 95]] == pytest.approx(0.02)
    sb, ss = osler_shares("stop-loss-buy"), osler_shares("stop-loss-sell")
    assert sb.sum() == pytest.approx(1.0) and ss.sum() == pytest.approx(1.0)
    assert sb[1:11].sum() == pytest.approx(0.143) and sb[90:].sum() == pytest.approx(0.069)
    assert sb[0] == pytest.approx(0.038) and sb[0] < tp[0]
    assert ss[90:].sum() == pytest.approx(0.143) and ss[1:11].sum() == pytest.approx(0.069)
    assert osler_shares("take-profit", "uniform") == pytest.approx(np.full(100, 0.01))


def test_appendix_net_order_flow() -> None:
    """Appendix: E[SL_b(kl) - TP_s(kl)] = (s_b(kl) rho - t_s(kl)) V, most
    negative at 00 (take-profits) and positive just above it; in the engine
    the stop-loss buys executed per take-profit sell at each band of endings
    match rho s_b / t_s."""
    f = osler_net_flow(0.72, 10.0)
    assert f == pytest.approx((osler_shares("stop-loss-buy") * 0.72 - osler_shares("take-profit")) * 10.0)
    assert f.argmin() == 0 and f[1:11].sum() > 0 > f[90:].sum()
    sb, tp = osler_shares("stop-loss-buy"), osler_shares("take-profit")
    slb = np.zeros(100)
    tps = np.zeros(100)
    for s in range(3):
        ev = simulate(M, None, {"D": 6.0, "sigma": 6.0, "lam": 0.2}, seed=s, max_steps=6000).events
        slb += ev["stop_loss_buys_by_ending"]
        tps += ev["take_profit_sells_by_ending"]
    for band in (slice(0, 1), slice(1, 11), slice(90, 100), slice(11, 90)):
        want = 0.72 * sb[band].sum() / tp[band].sum()
        assert slb[band].sum() / tps[band].sum() == pytest.approx(want, rel=0.15), band


def test_stop_losses_speed_trends_after_round_numbers() -> None:
    """Sec. II and Sec. IV: with stop-loss orders, which cluster just beyond
    round numbers, the move in the 15 minutes after a round number (ending
    00 or 50) is crossed is larger than after an arbitrary number crossed,
    and far larger than with take-profit orders alone; trends reverse less."""
    sl, tp = _runs("stop-loss"), _runs("take-profit")
    assert all(s["move_after_round"] > s["move_after_arbitrary"] for s in sl)
    assert min(s["move_after_round"] for s in sl) > 10 * max(s["move_after_round"] for s in tp)
    assert max(s["reversal_round"] for s in sl) < min(s["reversal_round"] for s in tp)
    assert sum(s["crossings_round"] for s in sl) > 1000


def test_take_profits_stop_trends_at_round_numbers() -> None:
    """Sec. III: take-profit orders, clustered at round numbers, make rates
    stop there: after a round number the onward move is smaller than after
    an arbitrary number, and reversals are at least as frequent."""
    tp = _runs("take-profit")
    assert all(s["move_after_round"] < s["move_after_arbitrary"] for s in tp)
    assert np.mean([s["reversal_round"] for s in tp]) >= np.mean([s["reversal_arbitrary"] for s in tp])
    # a hand-made path: 100 is reached from below at minute 2 and crossed (120 two minutes
    # later), 150 at minute 6 and reversed (140); the move counts from the minute's price
    path = [90, 99, 104, 110, 120, 130, 160, 155, 140, 120]
    move, rev, n_cross, n_rev = osler_crossing_moves(path, [100, 150], horizon=2)
    assert (n_cross, n_rev) == (1, 1) and rev == pytest.approx(0.5)
    assert move == pytest.approx(120 - 104)


def test_stop_losses_fatten_the_tails() -> None:
    """Sec. I.C: stop-loss feedback gives fat-tailed changes (kurtosis far
    above the normal's 3); without price impact the changes are normal."""
    none = _runs(None, lam=0.0)
    assert all(abs(s["kurtosis_1"] - 3) < 0.3 for s in none)
    sl = _runs("stop-loss")
    assert all(s["kurtosis_1"] > 10 for s in sl)
    rng = np.random.default_rng(0)
    walk = np.cumsum(rng.normal(size=20000))
    assert osler_kurtosis(walk) == pytest.approx(3.0, abs=0.15)
