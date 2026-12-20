"""PM-552, the dynamic-hedging feedback model.

Checked against R. Frey and A. Stremme, 'Market Volatility and
Feedback Effects from Dynamic Hedging', Mathematical Finance 7 (1997)
351-374 (discussion paper B-310, Bonn SFB 303): the volatility of Eq.
3.15, the hedge demand of Eq. 4.18, the bound of Proposition 4.1, the
super-volatility of Definition 4.3 and Proposition 4.4, the tracking
error of Proposition 4.2 and Eq. 4.20, and the numerical example of
Table 1.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from unde import simulate
from unde.analytic_hedging import (
    hedging_book,
    hedging_bound,
    hedging_call,
    hedging_delta,
    hedging_demand,
    hedging_gamma,
    hedging_prices,
    hedging_super_volatility,
    hedging_volatility,
)
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-552")

#: the book that reproduces the source's Table 1 (centre, spread, longest maturity)
BOOK = (100.0, 0.25, 0.25)
REFERENCE = 0.2
PRICES = (80.0, 90.0, 100.0, 110.0, 120.0)

#: the feedback-model column of the source's Table 1, at one, five and ten percent
TABLE_ONE = {
    0.01: (1.01, 1.02, 1.02, 1.02, 1.01),
    0.05: (1.06, 1.08, 1.09, 1.08, 1.06),
    0.10: (1.13, 1.18, 1.19, 1.18, 1.14),
}


def _surface(weight: float) -> tuple[float, list[float]]:
    """The input volatility and the volatility ratios of Table 1 at that hedging weight."""
    sigma = hedging_super_volatility(REFERENCE, weight, *BOOK)
    return (sigma, [hedging_volatility(sigma, price, weight, *BOOK) for price in PRICES])


def test_the_volatility_reproduces_the_numerical_example() -> None:
    """Table 1: the market volatility against the reference one, at five prices."""
    for weight, printed in TABLE_ONE.items():
        sigma, ratios = _surface(weight)
        assert sigma > REFERENCE
        for ratio, want in zip(ratios, printed, strict=True):
            assert abs(ratio - want) < 0.011, (weight, ratio, want)
        # the feedback is strongest where the book has its gamma, at the money
        assert ratios[2] == max(ratios)


def test_nobody_hedging_leaves_the_volatility_alone() -> None:
    """With no program traders Eq. 3.15 is one and the price is an ordinary diffusion."""
    for price in PRICES:
        assert hedging_volatility(REFERENCE, price, 0.0, *BOOK) == 1.0
    assert hedging_super_volatility(REFERENCE, 0.0, *BOOK) == REFERENCE
    run = simulate(MODEL, None, {}, seed=3, variant="no_program_traders")
    assert run.scalars["max_volatility_ratio"] == 1.0
    assert run.scalars["input_volatility"] == REFERENCE
    assert run.scalars["predicted_error"] == 0.0
    assert np.allclose(run.series["market volatility"], REFERENCE)
    assert np.allclose(run.series["hedge demand"], 0.0)


def test_a_heavier_hedging_weight_raises_the_volatility() -> None:
    """Eq. 3.15 rises with the share of the market that is replicating."""
    ratios = [_surface(weight)[1][2] for weight in (0.0, 0.01, 0.05, 0.10, 0.20)]
    assert all(later > earlier for earlier, later in pairwise(ratios))
    # and a wider book dilutes it, which is the source's main point
    wide = [hedging_super_volatility(REFERENCE, 0.10, 100.0, spread, 0.25)
            for spread in (0.10, 0.25, 0.50, 1.00)]
    assert all(later < earlier for earlier, later in pairwise(wide))


def test_the_demand_elasticity_obeys_the_proposition_4_1_bound() -> None:
    """Proposition 4.1 (i): Gamma is bounded by a number the book alone fixes."""
    for spread in (0.05, 0.10, 0.25, 0.50):
        bound = hedging_bound(spread)
        worst = max(hedging_demand(REFERENCE, float(price), 100.0, spread, 0.25)[1]
                    for price in hedging_prices(100.0, 401))
        assert worst < bound, (spread, worst, bound)
        # the bound tightens as the book spreads out, in inverse proportion
        assert abs(bound * spread - 2.0 / np.sqrt(2.0 * np.pi)) < 1e-12
    strikes, times, weights = hedging_book(*BOOK)
    assert abs(weights.sum() - 1.0) < 1e-12
    assert strikes.min() > 0.0 and times.min() > 0.0 and times.max() == BOOK[2]


def test_the_super_volatility_is_the_smallest_consistent_input() -> None:
    """Definition 4.3 and Proposition 4.4: the fixed point of the volatility map."""
    for weight in (0.01, 0.05, 0.10):
        sigma = hedging_super_volatility(REFERENCE, weight, *BOOK)
        worst = max(hedging_volatility(sigma, float(price), weight, *BOOK)
                    for price in hedging_prices(100.0))
        assert abs(sigma - REFERENCE * worst) < 1e-9 * REFERENCE
        # below it the market is more volatile than the input, which is the gap
        # Proposition 4.2 turns into a shortfall
        lower = 0.5 * (REFERENCE + sigma)
        under = max(hedging_volatility(lower, float(price), weight, *BOOK)
                    for price in hedging_prices(100.0))
        assert REFERENCE * under > lower


def test_hedging_at_the_super_volatility_covers_the_payoff() -> None:
    """Proposition 4.2 and Eq. 4.20: the error accrues upwards, or downwards if the
    hedge is computed at the reference volatility instead."""
    run = simulate(MODEL, None, {}, seed=5)
    assert run.scalars["hedges_above_the_market"]
    assert run.scalars["hedge_covers_payoff"]
    predicted = np.asarray(run.series["predicted error"], dtype=float)
    assert predicted[0] == 0.0
    assert np.all(np.diff(predicted) >= -1e-12)
    assert predicted[-1] > 0.0
    # the Black-Scholes pieces the hedge is built from
    sigma = run.scalars["input_volatility"]
    value = hedging_call(sigma, 100.0, 0.25, 100.0)
    assert 0.0 < value < 100.0
    # at the money the delta is a little over a half and the gamma is positive
    assert 0.5 < hedging_delta(sigma, 100.0, 0.25, 100.0) < 0.6
    assert hedging_gamma(sigma, 100.0, 0.25, 100.0) > 0.0
    assert hedging_delta(sigma, 100.0, 0.0, 120.0) == 1.0
    assert hedging_call(sigma, 100.0, 0.0, 120.0) == 20.0
    assert abs(run.series["option value"][0] - value) < 1e-12
    assert abs(run.series["hedge portfolio"][0] - value) < 1e-12

    naive = simulate(MODEL, None, {}, seed=5, variant="reference_input")
    assert not naive.scalars["hedges_above_the_market"]
    assert not naive.scalars["hedge_covers_payoff"]
    assert naive.scalars["input_volatility"] == REFERENCE
    assert np.all(np.diff(np.asarray(naive.series["predicted error"], dtype=float)) <= 1e-12)
    assert naive.scalars["predicted_error"] < 0.0
    assert naive.scalars["tracking_error"] < 0.0

    # the realised error is the predicted one plus a rebalancing error that shrinks
    # with the step, so a finer step brings the two together
    spreads = []
    for step in (0.001, 0.0002):
        gaps = [simulate(MODEL, None, {"step": step}, seed=seed).scalars["tracking_error"]
                - simulate(MODEL, None, {"step": step}, seed=seed).scalars["predicted_error"]
                for seed in range(1, 7)]
        spreads.append(float(np.std(gaps)))
    assert spreads[1] < spreads[0]
