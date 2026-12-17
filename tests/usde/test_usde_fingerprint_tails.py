"""WP-S1: degree-tail tests (power law against lognormal, exponential and truncated power law)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from unde.extremes.tails import sample_power_law
from usde.structure.tails import (
    MIN_POSITIVE,
    _log_norm_truncated,
    compare_truncated,
    degree_tail,
    fit_truncated,
    verdict,
)


def _truncated_sample(alpha: float, lam: float, n: int, seed: int) -> np.ndarray:
    k = np.arange(1, 200_000, dtype=np.float64)
    p = np.exp(-alpha * np.log(k) - lam * k)
    p /= p.sum()
    return np.sort(np.random.default_rng(seed).choice(k, size=n, p=p))


def test_usde_tails_truncated_normaliser_matches_the_direct_sum() -> None:
    k = np.arange(1, 200_000, dtype=np.float64)
    for a, lam, xmin in ((2.0, 0.02, 1.0), (2.5, 0.001, 3.0), (1.2, 0.5, 2.0)):
        kk = k[k >= xmin]
        direct = math.log(np.exp(-a * np.log(kk) - lam * kk).sum())
        assert _log_norm_truncated(a, lam, xmin) == pytest.approx(direct, rel=1e-12)
    # a tiny cut-off: summed part plus the integral tail against a 3e7-term sum
    kk = np.arange(1, 3 * 10**7, dtype=np.float64)
    direct = math.log((kk**-1.5 * np.exp(-1e-6 * kk)).sum())
    assert _log_norm_truncated(1.5, 1e-6, 1.0) == pytest.approx(direct, rel=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_usde_tails_truncated_parameters_are_recovered(seed: int) -> None:
    alpha, lam, _ = fit_truncated(_truncated_sample(2.0, 0.02, 20_000, seed), 1.0)
    assert alpha == pytest.approx(2.0, abs=0.03)
    assert lam == pytest.approx(0.02, rel=0.2)


def test_usde_tails_power_law_sample_is_not_ruled_out() -> None:
    x = sample_power_law(2.5, 1, 3000, np.random.default_rng(0), True)
    t = degree_tail(x, n_boot=50, seed=0)
    assert t.alpha == pytest.approx(2.5, abs=0.1)
    assert t.p_value is not None and t.p_value >= 0.1
    assert not t.verdict.startswith("ruled out")
    tpl = next(c for c in t.comparisons if c.alternative == "truncated_power_law")
    assert tpl.nested and tpl.favours != "truncated_power_law"
    assert {c.alternative for c in t.comparisons} == {"lognormal", "exponential", "truncated_power_law"}


def test_usde_tails_poisson_is_never_called_a_clean_power_law() -> None:
    t = degree_tail(np.random.default_rng(0).poisson(10, 3000), n_boot=50, seed=0)
    assert t.verdict != "power law not ruled out and preferred over all alternatives"


def test_usde_tails_geometric_is_ruled_out_or_an_alternative_wins() -> None:
    t = degree_tail(np.random.default_rng(0).geometric(0.1, 3000), n_boot=50, seed=0)
    assert t.verdict.startswith("ruled out") or t.verdict.startswith("alternative preferred")


def test_usde_tails_truncated_sample_prefers_the_truncation() -> None:
    t = degree_tail(_truncated_sample(1.8, 0.01, 20_000, 0), n_boot=0, seed=0)
    tpl = next(c for c in t.comparisons if c.alternative == "truncated_power_law")
    assert tpl.loglik_ratio is not None and tpl.loglik_ratio < 0
    assert tpl.favours == "truncated_power_law" and tpl.p_value is not None and tpl.p_value < 0.1


def test_usde_tails_nested_test_sign_and_p_value() -> None:
    tail = _truncated_sample(2.0, 0.02, 5_000, 7)
    _, lam, ll_tpl = fit_truncated(tail, 1.0)
    # a worse power law likelihood: R = ll_pl - ll_tpl < 0, p = erfc(sqrt(|R|))
    c = compare_truncated(tail, 1.0, 2.0, ll_tpl - 4.0)
    assert c.loglik_ratio == pytest.approx(-4.0, abs=1e-6)
    assert c.p_value == pytest.approx(math.erfc(2.0), rel=1e-6)
    assert c.favours == "truncated_power_law" and c.params["lambda"] == pytest.approx(lam)
    # a power law that beats the optimiser is clamped to the nested boundary lambda = 0, R = 0
    c = compare_truncated(tail, 1.0, 2.0, ll_tpl + 1.0)
    assert c.loglik_ratio == 0.0 and c.p_value == 1.0 and c.params["lambda"] == 0.0 and c.favours == "neither"


def test_usde_tails_refuses_small_or_flat_samples() -> None:
    t = degree_tail(np.arange(1, MIN_POSITIVE), n_boot=0)
    assert t.alpha is None and t.cannot_assess and t.verdict == "inconclusive"
    t = degree_tail(np.full(500, 4.0), n_boot=0)
    assert t.alpha is None and "three distinct values" in t.cannot_assess[0]
    assert degree_tail([], n_boot=0).cannot_assess == ["no nodes"]


def test_usde_tails_verdict_rule() -> None:
    from usde.schemas import DegreeTail, TailComparison

    def tc(alt: str, fav: str) -> TailComparison:
        return TailComparison(alternative=alt, favours=fav)  # type: ignore[arg-type]

    base = DegreeTail(n=100, p_value=0.5)
    assert verdict(base.model_copy(update={"p_value": 0.05})).startswith("ruled out")
    assert verdict(base.model_copy(update={"comparisons": [tc("lognormal", "power law"),
                                                           tc("exponential", "power law")]})) == \
        "power law not ruled out and preferred over all alternatives"
    assert verdict(base.model_copy(update={"comparisons": [tc("lognormal", "neither"),
                                                           tc("exponential", "exponential")]})) == \
        "alternative preferred: exponential"
    assert verdict(base.model_copy(update={"comparisons": [tc("lognormal", "neither"),
                                                           tc("exponential", "power law")]})) == \
        "power law not ruled out; not distinguishable from: lognormal"
