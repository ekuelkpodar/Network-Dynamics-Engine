"""Verification of PM-339 Coalescence-fragmentation herding (herding-clusters
rule of engine E1).

Source: Eguíluz, Zimmermann, 'Transmission of information and herd
behavior: an application to financial markets', Phys. Rev. Lett. 85, 5659
(2000), read as arXiv:cond-mat/9908069v4.
"""

from __future__ import annotations

import math

import numpy as np

from unde import analytic, simulate


def test_two_agents_match_the_exact_chain() -> None:
    """With N = 2 the pair is linked at an order with probability 1 - a."""
    n = 100_000
    for a in (0.3, 0.7):
        r = simulate("PM-339", seed=1, max_steps=n, N=2, a=a)
        sizes = np.abs(r.events["order"])
        p = analytic.herding_two_agent_order_share(a)
        assert abs(np.mean(sizes == 2) - p) < 5 * math.sqrt(p * (1 - p) / n)
        # buys and sells are equally likely
        assert abs(np.mean(r.events["order"] > 0) - 0.5) < 5 * math.sqrt(0.25 / n)
        # an order follows a geometric number of iterations of mean 1/a
        gaps = np.diff(np.concatenate([[0], r.events["time"]]))
        assert abs(gaps.mean() - 1 / a) < 5 * math.sqrt((1 - a) / a ** 2 / n)


def test_every_order_comes_from_isolated_agents_when_a_is_one() -> None:
    """a = 1 (h = 0): no links are ever made, every order has size 1."""
    r = simulate("PM-339", seed=2, max_steps=2000, N=50, a=1.0)
    assert np.all(np.abs(r.events["order"]) == 1)
    assert r.scalars["connectivity"] == 0.0 and analytic.herding_parameter(1.0) == 0.0
    # the log price is the sum of returns s / lambda
    assert abs(r.scalars["log_price"] - r.events["order"].sum() / 10_000) < 1e-12


def test_connectivity_rises_with_herding_and_stays_below_one() -> None:
    """Fig. 1(c): the connectivity fluctuates around a mean (0.78 in the source's
    run) that grows as a falls, staying below the critical value c* = 1."""
    means = []
    for a in (0.3, 0.1, 0.01):
        r = simulate("PM-339", seed=3, max_steps=20_000, N=10_000, a=a)
        c = r.series["connectivity"]
        means.append(float(c[c.size // 2:].mean()))
    assert means[0] < means[1] < means[2] < 1.0
    assert abs(means[2] - 0.78) < 0.05


def test_order_sizes_have_the_fat_tail_of_figure_2() -> None:
    """Fig. 2: for strong herding the returns (order sizes) fall off as a power
    law, the source's line having exponent alpha = 1.5 = beta - 1 with beta =
    5/2 for clusters (Fig. 3); with weak herding (a = 0.3) the tail is cut off."""
    assert analytic.herding_return_exponent(2.5) == 1.5

    def slope(a: float) -> float:
        r = simulate("PM-339", seed=4, max_steps=150_000, N=10_000, a=a)
        s = np.abs(r.events["order"][20_000:])
        bins = np.unique(np.logspace(0, 3, 16).astype(int))
        h, _ = np.histogram(s, bins=bins)
        d = h / np.diff(bins) / s.size
        x = np.sqrt(bins[:-1] * bins[1:])
        m = (d > 0) & (x >= 3) & (x <= 100)
        return float(np.polyfit(np.log(x[m]), np.log(d[m]), 1)[0])

    strong, weak = slope(0.1), slope(0.3)
    assert -1.9 < strong < -1.4, strong
    assert weak < strong - 0.4
