"""Verification of PM-428 selfish mining (Eyal and Sirer, arXiv 1311.0243,
Financial Cryptography 2014)."""

from __future__ import annotations

import itertools

import pytest

from unde import simulate
from unde.analytic_selfish import (
    sm_relative_revenue,
    sm_revenue_rates,
    sm_state_probabilities,
    sm_threshold,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-428")


def _run(alpha: float, gamma: float, variant: str | None = None, blocks: int = 200_000, seed: int = 1) -> dict:
    res = simulate(M, None, {"alpha": alpha, "gamma": gamma}, seed=seed, variant=variant, max_steps=blocks)
    return dict(res.scalars)


def test_state_probabilities_and_revenue_agree() -> None:
    """Eqs. (2)-(5) solve Eq. (1) and sum to one; Eqs. (6)-(7) give Eq. (8)."""
    for a in (0.1, 0.2, 0.3, 0.4, 0.45):
        p = sm_state_probabilities(a, 600)
        total = p["0"] + p["0'"] + sum(p[str(k)] for k in range(1, 601))
        assert total == pytest.approx(1.0, abs=1e-12)
        assert a * p["0"] == pytest.approx((1 - a) * (p["1"] + p["2"]))
        assert p["0'"] == pytest.approx((1 - a) * p["1"])
        assert a * p["3"] == pytest.approx((1 - a) * p["4"])
        assert p["above"] == pytest.approx(sum(p[str(k)] for k in range(3, 601)))
        for g in (0.0, 0.5, 1.0):
            rp, ro = sm_revenue_rates(a, g)
            assert rp + ro < 1.0  # intentional branching wastes blocks
            assert rp / (rp + ro) == pytest.approx(sm_relative_revenue(a, g), rel=1e-12)


def test_thresholds_of_observation_one() -> None:
    """Thresholds of Sec. 4.4: 1/3 at gamma 0, 1/4 at gamma 1/2, 0 at gamma 1."""
    assert sm_threshold(0.0) == pytest.approx(1 / 3)
    assert sm_threshold(0.5) == pytest.approx(1 / 4)
    assert sm_threshold(1.0) == 0.0
    for g in (0.0, 0.25, 0.5, 0.75):
        t = sm_threshold(g)
        assert sm_relative_revenue(t, g) == pytest.approx(t, abs=1e-12)
        assert sm_relative_revenue(t - 0.02, g) < t - 0.02
        assert sm_relative_revenue(min(t + 0.02, 0.5), g) > t + 0.02
    assert all(sm_relative_revenue(a, 1.0) >= a for a in (0.05, 0.1, 0.2, 0.3, 0.4))


def test_revenue_slope_above_threshold() -> None:
    """Observation 2: above the threshold the revenue grows faster than the pool."""
    for g in (0.0, 0.5):
        t = sm_threshold(g)
        alphas = [t + 0.01 * i for i in range(1, int((0.5 - t) / 0.01))]
        for lo, hi in itertools.pairwise(alphas):
            assert (sm_relative_revenue(hi, g) - sm_relative_revenue(lo, g)) / (hi - lo) > 1.0


@pytest.mark.parametrize(("alpha", "gamma"), [(0.2, 0.0), (0.3, 0.5), (0.35, 0.0), (0.4, 1.0), (0.45, 0.5)])
def test_engine_matches_equation_eight(alpha: float, gamma: float) -> None:
    """Sec. 4.3: the block-level simulation matches Eq. (8)."""
    s = _run(alpha, gamma)
    assert s["predicted_revenue"] == pytest.approx(sm_relative_revenue(alpha, gamma))
    assert s["pool_revenue"] == pytest.approx(sm_relative_revenue(alpha, gamma), abs=0.01)
    rp, ro = sm_revenue_rates(alpha, gamma)
    main = s["pool_main_blocks"] + s["others_main_blocks"]
    assert main / s["blocks_found"] == pytest.approx(rp + ro, abs=0.01)
    assert s["stale_blocks"] > 0


def test_honest_pool_earns_its_share() -> None:
    """The honest protocol pays the pool its share alpha, with no stale blocks;
    below the threshold selfish mining pays less than that, above it more."""
    s = _run(0.3, 0.0, "honest")
    assert s["stale_blocks"] == 0
    assert s["pool_revenue"] == pytest.approx(0.3, abs=0.005)
    below = _run(0.25, 0.0)
    above = _run(0.4, 0.0)
    assert below["pool_revenue"] < 0.25 - 0.01
    assert above["pool_revenue"] > 0.4 + 0.03
