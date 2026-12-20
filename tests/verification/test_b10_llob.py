"""PM-569, the locally linear latent order book.

Checked against J. Donier, J. Bonart, I. Mastromatteo and J.-P.
Bouchaud, 'A fully consistent, minimal model for non-linear market
impact', arXiv:1412.0141v4 (Quantitative Finance 15 (2015)
1109-1121): the stationary shape of Eq. 4, the amplitude of Eq. 12 and
Fig. 2, the square-root impact law of Eq. 15, the relaxation of Eq.
17, the path independence of Eq. 19 and the reversal of Section VI.
"""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np

from unde import simulate
from unde.analytic_llob import (
    llob_amplitude,
    llob_decay,
    llob_deposition,
    llob_impact,
    llob_impact_limits,
    llob_liquidity,
    llob_path_impact,
    llob_propagator_impact,
    llob_reversal_time,
    llob_stationary_shape,
    llob_volume_price,
    llob_width,
)
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-569")
DURATION = 0.1


def test_the_amplitude_interpolates_between_the_two_regimes() -> None:
    """Fig. 2 left: A / sqrt(m_0/J) runs from sqrt(m_0/(J pi)) to sqrt(2)."""
    for intensity in (0.001, 0.01, 0.1):
        slow = intensity / math.sqrt(math.pi)
        assert abs(llob_amplitude(intensity) - slow) < 0.02 * slow
    for intensity in (1e3, 1e4, 1e5):
        fast = math.sqrt(2.0 * intensity)
        assert abs(llob_amplitude(intensity) - fast) < 0.01 * fast
    # and it rises with the rate the whole way, sublinearly past the crossover
    amplitudes = [llob_amplitude(intensity) for intensity in (0.1, 1.0, 10.0, 100.0)]
    assert all(later > earlier for earlier, later in pairwise(amplitudes))
    ratios = [a / math.sqrt(m) for a, m in zip(amplitudes, (0.1, 1.0, 10.0, 100.0),
                                               strict=True)]
    assert all(later > earlier for earlier, later in pairwise(ratios))
    assert ratios[-1] < math.sqrt(2.0)
    assert llob_amplitude(0.0) == 0.0


def test_the_price_grows_as_the_square_root_of_the_time() -> None:
    """Eq. 12: y_t = A sqrt(D t) is an exact solution while the rate is constant."""
    for intensity, tolerance in ((0.1, 0.02), (1.0, 0.01), (10.0, 0.025)):
        run = simulate(MODEL, None, {"intensity": intensity}, seed=1)
        measured = run.scalars["amplitude"]
        predicted = run.scalars["predicted_amplitude"]
        assert abs(measured - predicted) < tolerance * predicted, (intensity, measured,
                                                                   predicted)
        assert run.scalars["square_root_law"]
        # the recorded path follows the square root, not a straight line
        times = np.asarray(run.t, dtype=float)
        prices = np.asarray(run.series["price"], dtype=float)
        during = (times > 0.0) & (times <= DURATION + 1e-12)
        scaled = prices[during] / np.sqrt(times[during])
        assert scaled.max() / scaled.min() < 1.1


def test_the_impact_grows_as_the_square_root_of_the_volume() -> None:
    """Eq. 15 and its two limits, and the liquidity that sets the prefactor."""
    assert llob_liquidity(2.0, 0.5) == 4.0
    assert abs(llob_width(1.0, 4.0) - 0.5) < 1e-12
    assert abs(llob_deposition(1.0, 1.0, 4.0) - 2.0) < 1e-12
    # doubling the volume at a fixed rate multiplies the impact by sqrt(2)
    one = llob_impact(10.0, 1.0, 1.0, 1.0)
    two = llob_impact(10.0, 2.0, 1.0, 1.0)
    assert abs(two / one - math.sqrt(2.0)) < 1e-9
    slow, fast = llob_impact_limits(0.01, 1.0, 1.0, 1.0)
    assert abs(llob_impact(0.01, 1.0, 1.0, 1.0) - slow) < 0.02 * slow
    big = 1e5
    slow, fast = llob_impact_limits(big, 1.0, 1.0, 1.0)
    assert abs(llob_impact(big, 1.0, 1.0, 1.0) - fast) < 0.01 * fast
    assert abs(fast - llob_path_impact(1.0, 1.0, 1.0)) < 1e-12
    # the propagator of Eq. 10 is the slow limit of the same thing
    assert abs(llob_propagator_impact(0.01, DURATION, 1.0, 1.0)
               - llob_impact_limits(0.01, 0.01 * DURATION, 1.0, 1.0)[0]) < 1e-12
    # and a run reaches the impact Eq. 15 predicts
    run = simulate(MODEL, None, {}, seed=1)
    assert abs(run.scalars["impact"] - run.scalars["predicted_impact"]) \
        < 0.025 * run.scalars["predicted_impact"]
    assert abs(run.scalars["traded"] - run.scalars["volume"]) < 1e-9
    assert run.scalars["manipulation_free"]


def test_the_impact_decays_as_the_propagator_says() -> None:
    """Eq. 17: after the meta-order the impact relaxes as sqrt(t) - sqrt(t - T)."""
    run = simulate(MODEL, None, {"intensity": 0.1}, seed=2)
    times = np.asarray(run.t, dtype=float)
    prices = np.asarray(run.series["price"], dtype=float)
    peak = run.scalars["impact"]
    after = times > DURATION + 1e-12
    for time, price in zip(times[after], prices[after], strict=True):
        assert abs(price / peak - llob_decay(DURATION, float(time))) < 0.02, time
    assert llob_decay(DURATION, 0.5 * DURATION) == 1.0
    # at long times it goes as the inverse square root of the time
    assert abs(llob_decay(DURATION, 100.0 * DURATION) - 0.5 / 10.0) < 0.01
    assert prices[-1] > 0.0
    assert run.scalars["decayed"] < 0.3


def test_a_front_loaded_schedule_ends_at_the_same_impact() -> None:
    """Eq. 19: at a large rate the impact depends on the volume, not on the schedule."""
    gaps = []
    for intensity, span, cells in ((10.0, 6.0, 1200.0), (30.0, 12.0, 2400.0)):
        over = {"intensity": intensity, "span": span, "cells": cells}
        uniform = simulate(MODEL, None, over, seed=1).scalars["impact"]
        ramped = simulate(MODEL, None, over, seed=1, variant="front_loaded").scalars["impact"]
        assert abs(ramped - uniform) < 0.08 * uniform, (intensity, ramped, uniform)
        gaps.append(abs(ramped - uniform) / uniform)
    # the gap is the O(J/m) correction of Eq. 18, so it shrinks with the rate
    assert gaps[1] < gaps[0]
    # both schedules trade the same volume
    over = {"intensity": 10.0}
    assert abs(simulate(MODEL, None, over, seed=1, variant="front_loaded").scalars["traded"]
               - simulate(MODEL, None, over, seed=1).scalars["traded"]) < 1e-3


def test_a_reversed_meta_order_finds_no_liquidity_behind_the_price() -> None:
    """Section VI: the round trip costs money, and the quotes are left asymmetric."""
    slow = simulate(MODEL, None, {"intensity": 0.1}, seed=3, variant="reversal")
    assert abs(slow.scalars["reversal_time"] / DURATION - 1.0 / 3.0) < 0.02
    assert abs(slow.scalars["predicted_reversal_time"]
               - llob_reversal_time(0.1, DURATION)) < 1e-12
    fast = simulate(MODEL, None, {}, seed=3, variant="reversal")
    assert fast.scalars["reversal_time"] < slow.scalars["reversal_time"]
    for run in (slow, fast):
        assert run.scalars["cost"] >= 0.0
        assert run.scalars["manipulation_free"]
    # a fast execution leaves far more volume in front of the price than behind it
    pushed = simulate(MODEL, None, {}, seed=3)
    book = np.asarray(pushed.node["book"], dtype=float)
    levels = np.asarray(pushed.node["price level"], dtype=float)
    assert abs(pushed.scalars["equilibrium_quote"]
               - llob_volume_price(0.01, 1.0, 1.0)) < 1e-12
    assert pushed.scalars["bid_distance"] > 0.0 and pushed.scalars["ask_distance"] > 0.0
    assert pushed.scalars["quote_asymmetry"] > 1.0
    # far from the price the book is still the stationary linear one it started from
    far = np.abs(levels) > 5.0
    assert np.allclose(book[far], -levels[far], rtol=0.0, atol=0.01)
    shape = llob_stationary_shape(levels, 1.0, 1.0, 4.0)
    assert abs(shape[levels > 0.0].min() + 0.5) < 1e-5
    assert float(np.gradient(shape, levels)[int(levels.size // 2)]) < 0.0
