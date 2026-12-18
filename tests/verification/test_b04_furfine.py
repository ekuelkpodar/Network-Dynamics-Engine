"""Verification of PM-419, Furfine's sequential default simulation (BIS
Working Paper 70, 1999; J. Money Credit Bank. 35, 111-128, 2003)."""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_furfine import (
    furfine_failures_by_loss_rate,
    furfine_rounds,
    furfine_significance,
)
from unde.models.catalogue import SPECS
from unde.substrates import StaticGraph

M = next(s for s in SPECS if s.id == "PM-419")


def test_worked_example_of_section_two() -> None:
    """pp. 6-7: A lends B 100 and B fails.  A loses 40 or 5; with capital 100
    A survives either way, with capital 15 it fails only at the 40% rate."""
    a, b = 0, 1
    x = np.zeros((2, 2))
    x[a, b] = 100.0
    for cap_a, theta, fails in [(100, 0.4, False), (100, 0.05, False), (15, 0.4, True), (15, 0.05, False)]:
        rounds = furfine_rounds(x, [cap_a, 1.0], theta, [b])
        assert (rounds[1:] == [[a]]) == fails
    # a loss equal to capital is not 'greater than' it
    assert furfine_rounds(x, [40.0, 1.0], 0.4, [b]) == [[b]]


def test_rounds_on_a_hand_worked_network() -> None:
    """Direct effect, second and third rounds (Figs. 1-2), with losses on
    every bank failed so far: bank 3 survives the failure of 1 alone but not
    of 1 and 2 together."""
    x = np.zeros((5, 5))
    x[1, 0] = 10.0  # 1 lent to 0
    x[2, 0] = 2.0
    x[2, 1] = 10.0
    x[3, 1] = 5.0
    x[3, 2] = 5.0
    x[4, 3] = 10.0
    cap = np.array([1.0, 3.0, 3.0, 3.0, 3.0])
    assert furfine_rounds(x, cap, 0.4, [0]) == [[0], [1], [2], [3], [4]]
    cap[2] = 5.0  # 2 now survives 0.4 * 12 = 4.8; 3 loses 0.4 * 5 = 2 < 3
    assert furfine_rounds(x, cap, 0.4, [0]) == [[0], [1]]
    # at a 100% loss rate 3 loses 5 > 3 on bank 1 alone and fails with 2
    assert furfine_rounds(x, cap, 1.0, [0]) == [[0], [1], [2, 3], [4]]


def _loans(n: int, m: int, rng: np.random.Generator) -> np.ndarray:
    x = np.zeros((n, n))
    for _ in range(m):
        i, j = rng.choice(n, 2, replace=False)
        x[i, j] += rng.exponential()
    return x


def test_failures_grow_with_the_loss_rate() -> None:
    """Fig. 3: the failures that follow the failure of the most significant
    bank (or of the top two) never fall as the loss rate rises; at 5% there
    are fewer than at 40%."""
    rng = np.random.default_rng(1)
    thetas = np.linspace(0, 1, 21)
    more = 0
    for _ in range(30):
        x = _loans(40, 120, rng)
        cap = 0.25 * x.sum(axis=1)
        order = furfine_significance(x)
        one = furfine_failures_by_loss_rate(x, cap, order[:1], thetas)
        two = furfine_failures_by_loss_rate(x, cap, order[:2], thetas)
        assert all(np.diff(one) >= 0) and all(np.diff(two) >= 0)
        assert one[0] == 0
        five, forty = furfine_failures_by_loss_rate(x, cap, order[:1], [0.05, 0.4])
        assert five <= forty
        more += forty > five
    assert more >= 10


def _graph(n: int, m: int, rng: np.random.Generator) -> StaticGraph:
    pairs: set[tuple[int, int]] = set()
    while len(pairs) < m:
        u, v = (int(a) for a in rng.choice(n, 2, replace=False))
        pairs.add((u, v))
    e = np.asarray(sorted(pairs), np.int64)
    w = rng.exponential(size=len(e))
    return StaticGraph.from_edges(n, e[:, 0], e[:, 1], w, directed=True)


def test_engine_matches_the_rounds() -> None:
    """On weighted directed networks (u -> v: u lent the weight to v) the
    engine's rounds are those of furfine_rounds, for every scenario."""
    rng = np.random.default_rng(4)
    for k, variant in enumerate([None, "second", "tenth", "top-two"]):
        g = _graph(50, 200, rng)
        x = np.zeros((50, 50))
        ptr, idx = np.asarray(g.indptr), np.asarray(g.indices)
        for u in range(50):
            for p in range(ptr[u], ptr[u + 1]):
                x[u, idx[p]] = g.weights[p]  # type: ignore[index]
        for theta in (0.4, 0.8, 1.0):
            r = simulate(M, g, {"theta": theta, "kappa": 0.2}, seed=k, variant=variant)
            fr = r.node["failed_round"]
            first = list(np.flatnonzero(fr == 0))
            want = furfine_rounds(x, 0.2 * x.sum(axis=1), theta, first)
            got = [sorted(int(i) for i in np.flatnonzero(fr == t)) for t in range(len(want))]
            assert got == want and int(fr.max()) == len(want) - 1
            assert r.scalars["contagious_failures"] == sum(len(w) for w in want[1:])
            assert r.stop_reason == "absorbed"


def test_scenarios_pick_the_largest_borrowers() -> None:
    """Sec. 3: the most significant bank is the one with the most funds
    borrowed from all others; 'second', 'tenth' and 'top-two' follow the same
    order.  Initial values name the failing banks instead."""
    rng = np.random.default_rng(7)
    g = _graph(30, 120, rng)
    borrowed = None
    picks = {}
    for variant in [None, "second", "tenth", "top-two"]:
        r = simulate(M, g, {"theta": 0.0}, seed=0, variant=variant)
        borrowed = r.node["borrowed"]
        picks[variant] = sorted(int(i) for i in np.flatnonzero(r.node["failed_round"] == 0))
        assert r.scalars["contagious_failures"] == 0  # nothing is lost at theta = 0
    assert borrowed is not None
    order = list(np.argsort(-borrowed, kind="stable"))
    assert picks[None] == [order[0]] and picks["second"] == [order[1]] and picks["tenth"] == [order[9]]
    assert picks["top-two"] == sorted(order[:2])
    init = np.zeros(30)
    init[[3, 5]] = 1
    r = simulate(M, g, {"theta": 1.0, "kappa": 0.0}, initial=init, seed=0)
    assert set(np.flatnonzero(r.node["failed_round"] == 0)) == {3, 5}
