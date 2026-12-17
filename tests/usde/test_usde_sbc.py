"""Simulation-based calibration: uniform ranks for an exact posterior, a flagged overconfident one, the region."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from usde.inference.likelihood_free.sbc import (
    N_RANK_DRAWS,
    SbcResult,
    binomial_region,
    chi2_uniform,
    covered,
    gate,
    rank_of,
)


def _run(scale: float, k: int = 400, seed: int = 0) -> SbcResult:
    """Normal mean with a N(0, 1) prior and one N(theta, 1) observation: the posterior is N(x / 2, 1 / 2).
    ``scale`` < 1 makes the reported posterior overconfident."""
    rng = np.random.default_rng(seed)
    res = SbcResult(["theta"], N_RANK_DRAWS)
    for _ in range(k):
        theta = rng.normal()
        x = rng.normal(theta, 1.0)
        draws = rng.normal(x / 2.0, scale * np.sqrt(0.5), size=(500, 1))
        res.add(np.array([theta]), draws[:N_RANK_DRAWS], draws, np.ones(500), np.array([3.92]), rng)
    return res


def test_usde_sbc_exact_posterior_is_calibrated() -> None:
    res = _run(1.0)
    t = res.table()["parameters"]["theta"]
    assert t["chi2_p"] > 0.01
    for lv, cov in t["coverage"].items():
        lo, hi = binomial_region(res.k, int(lv) / 100, 0.999)
        assert lo <= cov <= hi, (lv, cov)
    assert sum(t["rank_histogram"]) == res.k and len(t["rank_histogram"]) == 20


def test_usde_sbc_flags_an_overconfident_posterior() -> None:
    res = _run(0.4)
    t = res.table()["parameters"]["theta"]
    assert t["chi2_p"] < 1e-6 and t["coverage"]["90"] < 0.7 * res.k
    g = gate(res)
    assert not g["passed"] and not g["parameters"]["theta"]["coverage_ok"]


def test_usde_sbc_binomial_region_and_helpers() -> None:
    lo, hi = binomial_region(100, 0.9, 0.99)
    assert stats.binom.cdf(lo - 1, 100, 0.9) <= 0.005 and stats.binom.sf(hi, 100, 0.9) <= 0.005
    assert (lo, hi) == (82, 97)
    rng = np.random.default_rng(0)
    assert rank_of(np.array([0.55]), np.arange(10.0)[:, None] / 10, rng).tolist() == [6]
    ranks = [int(rank_of(np.array([1.0]), np.ones((4, 1)), rng)[0]) for _ in range(200)]
    assert set(ranks) == {0, 1, 2, 3, 4}  # ties broken at random
    c = covered(np.array([0.0, 5.0]), rng.normal(size=(1000, 2)), np.ones(1000), (0.9,))
    assert c[0.9].tolist() == [True, False]
    with pytest.raises(ValueError, match="equal bins"):
        chi2_uniform(np.zeros(10, dtype=np.int64), 98)
    stat, p, hist = chi2_uniform(np.arange(100, dtype=np.int64), 99)
    assert stat == 0.0 and p == pytest.approx(1.0) and hist == [5] * 20
