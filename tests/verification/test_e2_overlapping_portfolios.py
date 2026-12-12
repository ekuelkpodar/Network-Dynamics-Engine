"""Verification of PM-136 Overlapping-portfolio contagion (engine E2).

Source: Caccioli, Shrestha, Moore, Farmer, "Stability analysis of financial
contagion due to overlapping portfolios", arXiv:1210.5987v1.

Network: an arrow from a bank to an asset means the bank holds it; banks are
the first nodes.  The cascade itself is deterministic; the tests on random
networks state their statistical tolerances.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from unde import analytic, ensemble, simulate
from unde.substrates import bank_asset_random
from unde.substrates.static import StaticGraph


def _graph(holds: list[tuple[int, int]] | list[tuple[int, int, float]], n: int) -> StaticGraph:
    cols = list(zip(*holds, strict=True))
    weights = np.asarray(cols[2], float) if len(cols) == 3 else None
    return StaticGraph.from_edges(n, np.asarray(cols[0]), np.asarray(cols[1]), weights, directed=True)


#: banks 0, 1, 2 and assets 3, 4: bank 0 holds asset 3, bank 1 both, bank 2 asset 4
_CHAIN = [(0, 3), (1, 3), (1, 4), (2, 4)]


def test_hand_computed_cascade() -> None:
    """Three banks in a chain of two shared assets, every step by hand.

    Without weights each bank has the total 1: bank 0 holds 1 of asset 3,
    bank 1 holds 0.5 of each asset, bank 2 holds 1 of asset 4, so 1.5 of each
    asset is held in all.  With leverage 4 the equity is 0.25.
    """
    g = _graph(_CHAIN, 5)
    a = 1.1
    # bank 0 fails at the start and sells 1 of the 1.5 of asset 3
    p3 = math.exp(-a * 2 / 3)
    assert 0.5 * (1 - p3) > 0.25                      # bank 1 is insolvent in round 1
    # then asset 3 is sold entirely and a third of asset 4
    p4 = math.exp(-a / 3)
    assert 1 - p4 > 0.25                              # bank 2 is insolvent in round 2
    r = simulate("PM-136", g, leverage=4.0, market_impact=a, initial=[0])
    assert r.stop_reason == "absorbed" and r.scalars["rounds"] == 2 and r.scalars["n_failed"] == 3
    assert np.array_equal(r.node["failed_at"][:3], [0.0, 1.0, 2.0])
    assert np.array_equal(r.series["failed_banks"], [1.0, 2.0, 3.0])
    assert r.node["price"][3:] == pytest.approx([math.exp(-a), math.exp(-a)], rel=1e-14)
    assert r.scalars["failed_share"] == 1.0 and r.scalars["global_cascade"] == 1.0

    # with leverage 3.5 the equity is 1/3.5 = 0.2857 > 0.5 (1 - p3) = 0.2598: nothing spreads
    assert 0.5 * (1 - p3) < 1 / 3.5
    r = simulate("PM-136", g, leverage=3.5, market_impact=a, initial=[0])
    assert r.scalars["n_failed"] == 1 and r.scalars["rounds"] == 0
    assert r.node["price"][3:] == pytest.approx([p3, 1.0], rel=1e-14)
    assert np.isnan(r.node["failed_at"][1:3]).all()

    # a devalued asset: asset 3 loses 35%.  Bank 0 loses 0.35 > 0.25 and fails in round 1;
    # bank 1 loses 0.175 at first, then 0.5 (1 - 0.65 exp(-2a/3)) = 0.344 and fails in round 2;
    # bank 2 loses 1 - exp(-a/3) = 0.307 and fails in round 3
    assert 0.5 * (1 - 0.65 * p3) > 0.25 > 0.5 * 0.35
    r = simulate("PM-136", g, leverage=4.0, market_impact=a, shock=0.35, initial=[3])
    assert np.array_equal(r.node["failed_at"][:3], [1.0, 2.0, 3.0])
    assert r.node["price"][3:] == pytest.approx([0.65 * math.exp(-a), math.exp(-a)], rel=1e-14)
    assert r.series["lowest_price"][0] == 0.65

    # a loss equal to the equity leaves the bank solvent (Eq. 5): a 35% fall of one of 7
    # equal holdings against an equity of 1/20; with 6 holdings the bank fails
    for k, fails in ((7, False), (6, True)):
        one_bank = _graph([(0, 1 + j) for j in range(k)], 1 + k)
        r = simulate("PM-136", one_bank, initial=[1])
        assert bool(r.scalars["n_failed"]) is fails


def _fixed_point(amount: np.ndarray, equity: np.ndarray, alpha: float, base: np.ndarray,
                 failed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The failed banks and prices at the end, found one bank at a time: as long
    as some bank's loss exceeds its equity, the one with the largest excess
    fails.  Dense arithmetic, a different order of failures from the engine's."""
    failed = failed.copy()
    total = amount.sum(axis=0)
    while True:
        sold = amount[failed].sum(axis=0)
        price = base * np.exp(-alpha * np.divide(sold, total, out=np.zeros_like(sold), where=total > 0))
        excess = amount @ (1 - price) - equity * (1 + 1e-12)
        excess[failed] = -np.inf
        worst = int(np.argmax(excess))
        if not excess[worst] > 0:
            return failed, price
        failed[worst] = True


@pytest.mark.parametrize("weighted", [False, True])
def test_matches_a_direct_computation_of_the_fixed_point(weighted: bool) -> None:
    """Failures are permanent and prices only fall, so who has failed at the
    end does not depend on the order: the engine's rounds and a one-at-a-time
    computation must agree, bank by bank and price by price."""
    rng = np.random.default_rng(11)
    n_banks, n_assets = 60, 50
    seen = set()
    for trial in range(40):
        mask = rng.random((n_banks, n_assets)) < rng.uniform(1.0, 6.0) / n_assets
        amount = mask * (rng.uniform(0.5, 3.0, mask.shape) if weighted else 1.0)
        if not weighted:
            amount = amount / np.maximum(amount.sum(axis=1, keepdims=True), 1)
        i, j = np.nonzero(mask)
        g = StaticGraph.from_edges(n_banks + n_assets, i, n_banks + j,
                                   amount[i, j] if weighted else None, directed=True)
        leverage = rng.uniform(5.0, 30.0, n_banks) if weighted else np.full(n_banks, 20.0)
        alpha = float(rng.uniform(0.8, 1.5))
        start = rng.choice(n_banks + n_assets, size=3, replace=False)
        failed0 = np.zeros(n_banks, bool)
        failed0[start[start < n_banks]] = True
        base = np.ones(n_assets)
        base[start[start >= n_banks] - n_banks] = 0.65
        failed, price = _fixed_point(amount, amount.sum(axis=1) / leverage, alpha, base, failed0)
        r = simulate("PM-136", g, leverage=np.r_[leverage, np.ones(n_assets)], market_impact=alpha,
                     banks=n_banks, initial=[int(s) for s in start], seed=trial)
        assert r.stop_reason == "absorbed"
        assert np.array_equal(r.node["final_state"][:n_banks] == 1, failed)
        assert r.node["price"][n_banks:] == pytest.approx(price, rel=1e-12)
        assert r.scalars["n_failed"] == failed.sum() and r.scalars["n_banks"] == n_banks
        seen.add(int(failed.sum()))
    assert len(seen) > 5 and max(seen) > 30, "the trials should cover small and large cascades"


def test_weighted_holdings_follow_equations_4_to_7() -> None:
    """Unequal amounts and leverages: Q = [[30, 10], [10, 40]] (banks 0, 1;
    assets 2, 3), leverages 10 and 8, so equities 4 and 6.25.  Asset 2 loses
    20%: bank 0 loses 6 > 4 and fails, bank 1 loses 2.  Bank 0 sells 30 of 40
    of asset 2 and 10 of 50 of asset 3; bank 1 then loses
    10 (1 - 0.8 exp(-0.75 a)) + 40 (1 - exp(-0.2 a))."""
    g = _graph([(0, 2, 30.0), (0, 3, 10.0), (1, 2, 10.0), (1, 3, 40.0)], 4)
    for a, fails in ((0.5, True), (0.2, False)):
        loss = 10 * (1 - 0.8 * math.exp(-0.75 * a)) + 40 * (1 - math.exp(-0.2 * a))
        assert (loss > 6.25) is fails
        r = simulate("PM-136", g, leverage=[10.0, 8.0, 1.0, 1.0], market_impact=a, shock=0.2, initial=[2])
        assert r.scalars["n_failed"] == (2 if fails else 1)
        expected = ([0.8 * math.exp(-a), math.exp(-a)] if fails
                    else [0.8 * math.exp(-0.75 * a), math.exp(-0.2 * a)])
        assert r.node["price"][2:] == pytest.approx(expected, rel=1e-14)
        # what a bank's holdings are still worth, as a share of their initial value
        assert r.node["price"][1] == pytest.approx((10 * expected[0] + 40 * expected[1]) / 50, rel=1e-14)


def _equal_degree(n_banks: int, n_assets: int, k: int, rng: np.random.Generator) -> StaticGraph:
    """Every bank holds k different assets drawn uniformly."""
    held = rng.integers(0, n_assets, size=(n_banks, k))
    while True:
        srt = np.sort(held, axis=1)
        again = np.flatnonzero((np.diff(srt, axis=1) == 0).any(axis=1))
        if not again.size:
            break
        held[again] = rng.integers(0, n_assets, size=(again.size, k))
    return StaticGraph.from_edges(n_banks + n_assets, np.repeat(np.arange(n_banks), k),
                                  n_banks + held.ravel(), directed=True)


@pytest.mark.parametrize("k", [3, 4])
def test_first_round_matches_the_branching_number(k: int) -> None:
    """The source's Eq. 18 gives the expected number of banks a failed bank
    brings down directly, (k - 1) mu_a P(Poisson(mu_a) <= l* - 2), when every
    bank holds k assets; the factor k - 1 counts the assets other than the one
    through which the bank itself was reached.  The first bank to fail was
    reached through none, so the banks failing in round 1 number k / (k - 1)
    times that on average.

    10,000 banks and assets, 6 networks with 1,000 random first failures each,
    stopped after one round.  The tolerance is 4 standard errors of the mean
    of the 6 network averages.  Two banks that share two assets, which the
    formula leaves out, add about k^4 / (2 x 10,000) < 0.02.
    """
    rng = np.random.default_rng(100 + k)
    n = 10_000
    means = []
    for s in range(6):
        g = _equal_degree(n, n, k, rng)
        e = ensemble("PM-136", g, n=1000, seed=s, shock_side="bank", banks=n, max_steps=1)
        means.append(float(e.scalars["n_failed"].mean()) - 1.0)
    expected = analytic.portfolio_branching_number(k, 1.0, 20.0, 1.0536) * k / (k - 1)
    # the same number written out: l* = 4 for k = 4 and 6 for k = 3 (alpha / ln(20 / (20 - k)) = 4.72, 6.48)
    largest = {3: 6, 4: 4}[k]
    assert analytic.portfolio_largest_fatal_overlap(k, 20.0, 1.0536) == largest
    by_hand = k * k * sum(math.exp(-k) * k ** j / math.factorial(j) for j in range(largest - 1))
    assert expected == pytest.approx(by_hand, rel=1e-12)
    se = float(np.std(means, ddof=1)) / math.sqrt(len(means))
    assert abs(float(np.mean(means)) - expected) < 4 * se + 0.02, (np.mean(means), expected, se)


def _contagion(n: int, assets: int, mu: float, runs: int, networks: int, **params: object) -> tuple[float, float]:
    """Share of runs with a global cascade (more than 5% of the banks) and the
    mean share of failed banks in those runs, over several random networks."""
    cascade, share = [], []
    for s in range(networks):
        g = bank_asset_random(n, assets, mu, seed=1000 * s + round(100 * mu))
        e = ensemble("PM-136", g, n=runs // networks, seed=s, params=dict(params))
        cascade.append(e.scalars["global_cascade"])
        share.append(e.scalars["failed_share"])
    hit = np.concatenate(cascade) > 0
    return float(hit.mean()), float(np.concatenate(share)[hit].mean()) if hit.any() else math.nan


def test_contagion_window() -> None:
    """The paper's central result (Sec. 4.1, Fig. 2 left): global cascades
    happen only between two values of the average number of assets per bank,
    about 1 and about 9.3 for as many banks as assets; near the upper end they
    are rare but take almost every bank.

    Outside the window (0.5 and 12 assets per bank) no run of 600 gives a
    global cascade: below 1 the network has no part with 5% of the banks, and
    in trials of 1,000 runs each at 12 and at 13 assets per bank none was
    global.  Inside, the figure's probabilities at 1.5 and 3 assets per bank
    (0.58 and 0.93, read off the figure to +-0.01) are compared at the paper's
    size, 10,000 banks and assets, with 400 runs; the tolerance is 3.5 standard
    errors of the difference of two proportions (400 runs here, 1,000 in the
    paper) plus the reading error.  The points on the right flank of the
    figure depend on the impact constant and are not asserted (see the spec).
    """
    for mu in (0.5, 12.0):
        p, _ = _contagion(3000, 3000, mu, 600, 3)
        assert p == 0.0
    for mu, paper in ((1.5, 0.58), (3.0, 0.93)):
        p, extent = _contagion(10_000, 10_000, mu, 400, 4)
        tol = 3.5 * math.sqrt(paper * (1 - paper) * (1 / 400 + 1 / 1000)) + 0.01
        assert abs(p - paper) < tol, (mu, p, paper)
        # Fig. 2 left: at these points the extent equals the probability to the eye
        assert abs(extent - paper) < 0.03
    # robust yet fragile: at 8 assets per bank cascades are not the rule, but one that
    # happens takes more than 99% of the banks; the extent is the same for both shocks (Fig. 3)
    p_asset, extent_asset = _contagion(3000, 3000, 8.0, 600, 3)
    p_bank, extent_bank = _contagion(3000, 3000, 8.0, 600, 3, shock_side="bank")
    assert 0.05 < p_bank < p_asset < 0.8
    assert extent_asset > 0.99 and extent_bank > 0.99
    assert extent_asset == pytest.approx(extent_bank, abs=0.002)


@pytest.mark.parametrize(("mu", "alpha", "paper"), [(3.0, 0.5, 0.57), (5.0, 0.7, 0.39), (5.0, 1.0, 0.865)])
def test_figure_4_right_impact_sweep(mu: float, alpha: float, paper: float) -> None:
    """Fig. 4, right panel: probability of a global cascade after the failure
    of a random bank, against the impact constant, for 3 and 5 assets per bank
    (10,000 banks and assets, leverage 20).  Values read off the figure to
    +-0.01.  400 runs on 4 networks here, 1,000 runs in the paper: the tolerance
    is 3.5 standard errors of the difference of two proportions plus the
    reading error."""
    p, _ = _contagion(10_000, 10_000, mu, 400, 4, shock_side="bank", market_impact=alpha)
    tol = 3.5 * math.sqrt(paper * (1 - paper) * (1 / 400 + 1 / 1000)) + 0.01
    assert abs(p - paper) < tol, (p, paper, tol)


def test_analytic_bounds() -> None:
    # Eq. 19 as printed (no impact constant) is the bound for alpha = 1
    for k in (2, 5, 9):
        bound = 1 / math.log(20 / (20 - k))
        assert analytic.portfolio_largest_fatal_overlap(k, 20.0, 1.0) == math.ceil(bound) - 1
    # one asset cannot cost a bank its equity when it holds at least lambda of them
    assert analytic.portfolio_largest_fatal_overlap(20, 20.0, 1.0536) == 0
    assert analytic.portfolio_branching_number(20, 1.0, 20.0, 1.0536) == 0.0
    assert analytic.portfolio_contagion_onset(4.0) == 0.5
