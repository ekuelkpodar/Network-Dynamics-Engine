"""Verification of PM-451 Spin model of markets (spin-market rule of engine
E1).

Source: Bornholdt, 'Expectation bubbles in a spin model of markets:
intermittency from frustration across scales', Int. J. Mod. Phys. C 12, 985
(2001), read as arXiv:cond-mat/0105224v2.
"""

from __future__ import annotations

import math

import numpy as np

from unde import analytic, simulate
from unde.substrates import lattice
from unde.substrates.static import StaticGraph

_G = lattice((32, 32), periodic=True)


def _autocorr(x: np.ndarray, lag: int) -> float:
    return float(np.corrcoef(x[:-lag], x[lag:])[0, 1])


def test_without_the_global_coupling_it_is_the_ising_model() -> None:
    """alpha = 0 leaves the heat-bath Ising model: below Tc = 2.269 (quoted in
    the source) the 32 x 32 lattice orders with Onsager's magnetisation, above
    it it does not."""
    assert abs(analytic.spin_market_critical_temperature() - 2.269) < 1e-3
    cold = simulate("PM-451", _G, seed=1, max_steps=4000, alpha=0.0, T=1.5)
    m = np.abs(cold.events["magnetization"][1000:])
    assert abs(m.mean() - analytic.spin_market_ising_magnetization(1.5)) < 0.01
    hot = simulate("PM-451", _G, seed=1, max_steps=4000, alpha=0.0, T=3.0)
    assert np.abs(hot.events["magnetization"][1000:]).mean() < 0.15


def test_strategies_follow_the_majority_rule_of_eq_3() -> None:
    """A lone trader is always in the majority, so Eq. (3) makes it a
    fundamentalist, and its field -alpha C M = -alpha S makes the spin flip
    with probability 1 / (1 + exp(-2 alpha / T)) at every update."""
    alone = StaticGraph.from_edges(1, np.empty(0, np.int64), np.empty(0, np.int64))
    n = 20_000
    alpha, t = 1.0, 2.0
    for variant in (None, "instant"):
        r = simulate("PM-451", alone, seed=2, max_steps=n, alpha=alpha, T=t, variant=variant)
        m = r.events["magnetization"]
        flip = 1.0 / (1.0 + math.exp(-2.0 * alpha / t))
        assert abs(np.mean(m[1:] != m[:-1]) - flip) < 5 * math.sqrt(flip * (1 - flip) / n)
        assert r.scalars["chartist_fraction"] == 0.0
    # the tracked strategies give the same dynamics as Eq. (4) on the lattice
    a = simulate("PM-451", _G, seed=3, max_steps=20_000)
    b = simulate("PM-451", _G, seed=3, max_steps=20_000, variant="instant")
    ma, mb = (np.abs(x.events["magnetization"][1000:]).mean() for x in (a, b))
    assert abs(ma - mb) < 0.2 * mb


def test_returns_are_fat_tailed_with_clustered_volatility() -> None:
    """Figs. 2 to 4: with the global coupling the returns are far from Gaussian
    and large ones come in bursts (the absolute returns stay correlated over
    many sweeps); the Ising model above Tc forgets within a few sweeps."""
    for alpha, t in ((4.0, 1.5), (8.0, 1.0)):
        r = simulate("PM-451", _G, seed=4, max_steps=30_000, alpha=alpha, T=t)
        ret = r.events["return"][1000:]
        assert r.scalars["return_kurtosis"] > 8.0
        a = np.abs(ret)
        assert _autocorr(a, 10) > 0.1 and _autocorr(a, 30) > 0.03
        assert np.abs(r.events["magnetization"][1000:]).mean() < 0.3
    hot = simulate("PM-451", _G, seed=4, max_steps=30_000, alpha=0.0, T=3.0)
    assert _autocorr(np.abs(hot.events["return"][1000:]), 10) < 0.08


def test_chartists_come_with_volatility() -> None:
    """Fig. 5: phases of high volatility coincide with many chartists."""
    r = simulate("PM-451", _G, seed=5, max_steps=30_000)
    a = np.abs(r.events["return"][1000:])
    vol = np.convolve(a, np.ones(20) / 20, "same")
    chart = r.events["chartists"][1000:]
    assert np.corrcoef(chart, vol)[0, 1] > 0.4
