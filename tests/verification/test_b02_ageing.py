"""Verification of PM-485 Interdependency model of ageing (dependency-ageing
rule of engine E1).

Source: Vural, Morrison, Mahadevan, Phys. Rev. E 89, 022811 (2014), read as
arXiv:1301.6375v3, 'Increased network interdependency leads to aging'.
"""

from __future__ import annotations

import numpy as np

from unde import analytic, simulate


def _runs(n_runs: int, variant: str | None = None, **params: float) -> list:
    return [simulate("PM-485", seed=s, variant=variant, max_steps=100_000, **params) for s in range(n_runs)]


def test_grown_networks_have_the_source_degree_statistics() -> None:
    """Sec. IV: P(1), the share of parts with a single provider, is 0.5 for the
    neutral and 0.6 for the preferential networks, and Eq. (6) then gives
    <a> = 1.75 and 1.80."""
    for variant, p1_src, a_src in ((None, 0.5, 1.75), ("preferential", 0.6, 1.80)):
        sc = [r.scalars for r in _runs(5, variant, N=20_000, gamma0=0.5)]
        p1 = np.mean([s["provider_one_share"] for s in sc])
        a = np.mean([analytic.ageing_initial_slope_factor(s["provider_one_share"],
                                                          s["provider_one_one_share"]) for s in sc])
        assert abs(p1 - p1_src) < 0.04
        assert abs(a - a_src) < 0.04


def test_vitality_first_falls_at_the_rate_of_eq_6() -> None:
    """Fig. 1: early on the vitality falls by <a> gamma0 per step, more than
    the gamma0 of unlinked parts."""
    g0 = 0.0025
    for variant in (None, "preferential"):
        runs = _runs(40, variant, N=20_000, gamma0=g0)
        first = np.array([1.0 - r.events["vitality"][0] for r in runs])
        a = np.mean([r.scalars["initial_slope_factor"] for r in runs])
        se = first.std() / np.sqrt(first.size)
        assert abs(first.mean() - a * g0) < 4 * se + 0.03 * a * g0
        assert first.mean() > 1.5 * (1.0 - analytic.ageing_unlinked_vitality(1, g0))


def test_collapse_comes_near_the_critical_vitality_of_eq_7() -> None:
    """Fig. 1 and Eq. (7): the vitality decays slowly to about phi_c = P(1)
    and then collapses in one step."""
    for variant, phi_c in ((None, 0.5), ("preferential", 0.6)):
        before = []
        for r in _runs(30, variant):
            v = np.concatenate([[1.0], r.events["vitality"]])
            k = int(np.argmax(-np.diff(v)))
            before.append(v[k])
            assert v[k] - v[k + 1] > 0.3
        assert abs(np.mean(before) - analytic.ageing_critical_vitality(phi_c)) < 0.08


def test_lifetimes_sharpen_with_size_and_repair_prolongs_life() -> None:
    """Fig. 1 insets: larger networks have sharper lifetime distributions.
    Fig. 4a: repair lengthens life; yet even with gamma1 = gamma0 the system
    decays and dies, since a repaired part whose providers are mostly broken
    fails again (Sec. III)."""
    def cv(n: int) -> float:
        t = np.array([r.scalars["lifetime"] for r in _runs(40, N=n)], float)
        return float(t.std() / t.mean())

    assert cv(20_000) < 0.7 * cv(500)
    base = np.mean([r.scalars["lifetime"] for r in _runs(20)])
    equal = [r.scalars["lifetime"] for r in _runs(20, gamma1=0.0025)]
    assert all(t is not None for t in equal) and np.mean(equal) < 2 * base
    fixed = np.mean([r.scalars["lifetime"] for r in _runs(20, gamma1=0.05)])
    assert fixed > 2 * base
