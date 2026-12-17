"""Verification of PM-429 Approximate majority (approximate-majority rule
of engine E1).

Source: D. Angluin, J. Aspnes, D. Eisenstat, 'A simple population protocol
for fast robust approximate majority', Distrib. Comput. 21, 87-102 (2008).
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_majority import AM_FIG2_SLOPES, am_mean_field


def _time(n: int, x0: int, y0: int, seeds: int = 10) -> float:
    return float(np.mean([simulate("PM-429", None, seed=s, n=n, x0=x0, y0=y0).scalars["parallel_time"]
                          for s in range(seeds)]))


def test_converges_in_order_n_log_n_interactions() -> None:
    """Theorem 1 and Fig. 2: from half x and half y, and from one x and one
    y among blanks, consensus takes about 3.03 ln n and 2.55 ln n units of
    parallel time (n interactions each) for n from 100 to 100,000."""
    for n in (100, 1000, 10_000, 100_000):
        half = _time(n, n // 2, n // 2)
        one = _time(n, 1, 1)
        assert abs(half / np.log(n) / AM_FIG2_SLOPES[0] - 1) < 0.15
        assert abs(one / np.log(n) / AM_FIG2_SLOPES[1] - 1) < 0.15
        assert one < half


def test_follows_the_mean_field_limit_of_the_table() -> None:
    """The transition table of Section 3, in the large-n limit: the fractions
    follow x' = x(b - y), y' = y(b - x), b' = 2xy - b(x + y)."""
    n = 100_000
    r = simulate("PM-429", None, seed=1, n=n, x0=60_000, y0=40_000, max_steps=6)
    rows = np.column_stack([r.series[k] for k in ("x", "blank", "y")]) / n
    ref = am_mean_field(0.6, 0.4, np.arange(7.0))
    assert np.abs(rows[:, :3] - ref[:, [0, 2, 1]]).max() < 0.01


def test_large_enough_majority_wins() -> None:
    """Theorem 2: with a lead well above sqrt(n) log n the initial majority
    wins (here every time); with no lead each value wins about half the
    time."""
    n = 10_000
    lead = int(3 * np.sqrt(n) * np.log(n))
    wins = [simulate("PM-429", None, seed=s, n=n, x0=(n + lead) // 2, y0=(n - lead) // 2).scalars
            for s in range(30)]
    assert all(w["majority_won"] for w in wins)
    even = [simulate("PM-429", None, seed=s, n=1000, x0=500, y0=500).scalars["winner"] for s in range(200)]
    assert 70 < sum(1 for w in even if w == 1) < 130


def test_tolerates_a_few_byzantine_agents() -> None:
    """Section 7: with o(sqrt n) Byzantine agents (here always acting as y),
    convergence is relaxed to reaching the x corner (here at least
    n - sqrt(n) agents x); a clear x majority still gets there in O(n log n)
    interactions and stays well above half for hundreds of units of
    parallel time.  Byzantine agents of the order of n stop it."""
    n = 10_000
    lead = int(3 * np.sqrt(n) * np.log(n))
    x0, y0 = (n + lead) // 2, (n - lead) // 2
    few = [simulate("PM-429", None, seed=s, n=n, x0=x0, y0=y0, z=10, max_steps=300).scalars
           for s in range(10)]
    assert all(r["corner_value"] == 1 for r in few)
    assert np.mean([r["corner_time"] for r in few]) < 5 * np.log(n)
    assert min(r["lowest_after_corner"] for r in few) > n / 2
    many = simulate("PM-429", None, seed=1, n=n, x0=x0, y0=y0, z=n // 2, max_steps=300).scalars
    assert many["corner_value"] != 1
