"""Verification of PM-571 Schumpeterian creative-destruction model
(schumpeter rule of engine E1).

Source: Thurner, Klimek, Hanel, New J. Phys. 12, 075029 (2010), read as
arXiv:0909.3482v1.
"""

from __future__ import annotations

import numpy as np

from unde import analytic, simulate
from unde.engines.e1_schumpeter import rule_table, schumpeter_step
from unde.engines.rng import seed_state


def _kurtosis(x: np.ndarray) -> float:
    return float(np.mean((x - x.mean()) ** 4) / x.var() ** 2)


def test_constructive_rules_alone_reach_the_closure() -> None:
    """Sec. 2 and 6: with production rules only (r- = 0) and no spontaneous
    events, goods are never lost and the economy ends in the closure of the
    starting set under the production table."""
    n = 200
    for seed in range(5):
        rng = np.random.default_rng(seed)
        pp, pa, pb = rule_table(n, 1.5, rng)
        dp, da, db = rule_table(n, 0.0, rng)
        s = np.zeros(n, np.int64)
        s[rng.choice(n, 20, replace=False)] = 1
        want = analytic.schumpeter_closure(s, pp, pa, pb)
        state = seed_state(np.uint64(seed))
        order = np.arange(n, dtype=np.int64)
        for _ in range(n):
            if schumpeter_step(s, order, pp, pa, pb, dp, da, db, 0.0, state) == 0:
                break
        assert np.array_equal(s, want)
    d = simulate("PM-571", seed=1, max_steps=300, r_neg=0.0, p=0.0, r_pos=3.0).events["diversity"]
    assert np.all(np.diff(d) >= 0)


def test_balance_of_rules_sets_the_diversity() -> None:
    """Sec. 3: with far more destructive than productive rules the economy
    sinks to low diversity, with far more productive ones it fills up."""
    low = simulate("PM-571", seed=1, max_steps=3000, r_pos=10.0, r_neg=40.0).events["diversity"][1000:]
    high = simulate("PM-571", seed=1, max_steps=3000, r_pos=40.0, r_neg=10.0).events["diversity"][1000:]
    assert low.mean() < 0.25 and high.mean() > 0.9


def test_innovation_rate_sets_the_three_regimes_of_figure_6() -> None:
    """Fig. 6 (N = 100, r+ = 10, r- = 15): at p = 0.01 the goods never settle;
    at p = 10^-4 plateaus alternate with restructuring; at p = 10^-6 the
    system freezes."""
    def change_share(p: float) -> float:
        out = []
        for seed in range(5):
            d = simulate("PM-571", seed=seed, max_steps=10_000, p=p).events["diversity"][1000:]
            out.append(np.mean(np.diff(d) != 0))
        return float(np.median(out))

    fast, mid, slow = change_share(0.01), change_share(1e-4), change_share(1e-6)
    assert fast > 0.8 and 0.05 < mid < 0.6 and slow < 0.02


def test_diversity_changes_are_fat_tailed() -> None:
    """Table 1: the percent increments of the model's time series have
    kurtosis 3.77 at p = 0.01 and 9.63 at p = 10^-4: near Gaussian when
    innovation is frequent, fat-tailed when it is rare."""
    def kurt(p: float) -> float:
        ks = []
        for seed in range(5):
            d = simulate("PM-571", seed=seed, max_steps=10_000, p=p).events["diversity"][1000:]
            ks.append(_kurtosis(np.diff(d) / d[:-1]))
        return float(np.mean(ks))

    k_fast, k_slow = kurt(0.01), kurt(1e-4)
    assert 3.0 < k_fast < 4.5
    assert k_slow > 6.0
