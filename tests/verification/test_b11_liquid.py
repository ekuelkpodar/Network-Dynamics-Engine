"""PM-540, liquid democracy.

Checked against A. Kahng, S. Mackenzie and A. D. Procaccia, 'Liquid
democracy: an algorithmic perspective', J. Artif. Intell. Res. 70 (2021)
1223: Example 1 (local delegation on a star), Example 2 (GreedyCap with
unbounded competences), Algorithm 1 and the positive-gain and do-no-harm
properties of Theorem 2.
"""

from __future__ import annotations

import math

import numpy as np

from unde import simulate
from unde.analytic_liquid import (
    greedy_cap_counterexample,
    local_loss_bound,
    star_direct_probability,
    weighted_majority_probability,
)
from unde.engines.e10_liquid import approvals, build_network, greedy_cap, random_delegation
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-540")


def test_local_delegation_harms_on_the_star() -> None:
    """Example 1: every leaf (2/3) approves the centre (4/5), so random delegation is right
    with chance 4/5 while direct voting tends to 1: gain -> -1/5."""
    run = simulate(MODEL, None, {"min_voters": 11, "max_voters": 1001, "steps": 3,
                                 "trials": 10}, seed=1, variant="star")
    n = run.t[1:].astype(int)
    direct = np.asarray(run.series["correct (direct)"][1:])
    local = np.asarray(run.series["correct (random delegation)"][1:])
    greedy = np.asarray(run.series["correct (GreedyCap)"][1:])
    exact = np.array([star_direct_probability(int(k)) for k in n])
    assert np.max(np.abs(direct - exact)) < 0.03
    assert np.all(np.abs(local - 0.8) < 0.03)
    assert direct[-1] > 0.99 and run.scalars["gain_random_delegation"] < -0.17
    # GreedyCap lets at most C - 1 leaves delegate to the centre: it does no harm
    assert greedy[-1] > 0.99
    assert np.all(np.asarray(run.series["share delegating (random delegation)"][1:])
                  > 1 - 1.5 / n)
    assert math.isclose(local_loss_bound([0.8, 0.7]), 0.2 * 0.3)


def test_greedy_cap_loses_without_bounded_competences() -> None:
    """Example 2: one edge from voter 1 (1/3) to voter 2 (2/3), k voters with p = 1 and
    k - 1 with p = 0. GreedyCap is right with chance 2/3, direct voting 7/9."""
    for k in (3, 20, 200):
        greedy, direct = greedy_cap_counterexample(k)
        assert math.isclose(greedy, 2 / 3) and math.isclose(direct, 7 / 9)
    p = np.array([1 / 3, 2 / 3, 1, 1, 1, 0, 0])
    knows = [np.array([1])] + [np.array([], np.int64)] * 6
    sink = greedy_cap(approvals(p, knows, 0.1), 2, np.random.default_rng(0))
    assert sink.tolist() == [1, 1, 2, 3, 4, 5, 6]
    w = np.bincount(sink, minlength=7)
    keep = w > 0
    assert math.isclose(weighted_majority_probability(w[keep], p[keep]), 2 / 3)
    assert math.isclose(weighted_majority_probability(np.ones(7, int), p), 7 / 9)


def test_delegation_gains_on_random_networks() -> None:
    """With competences in [0.3, 0.7] direct voting is a coin flip; delegating up to more
    competent acquaintances makes the majority almost always right (positive gain), and
    GreedyCap never does worse than direct voting by more than noise (do no harm)."""
    run = simulate(MODEL, None, {"steps": 5, "trials": 10}, seed=2)
    direct = np.asarray(run.series["correct (direct)"][1:])
    local = np.asarray(run.series["correct (random delegation)"][1:])
    greedy = np.asarray(run.series["correct (GreedyCap)"][1:])
    assert np.all(np.abs(direct[1:] - 0.5) < 0.15)
    assert np.all(greedy >= direct - 0.03)
    assert greedy[-1] > 0.98 and local[-1] > 0.98
    assert run.scalars["gain_greedy_cap"] > 0.3


def test_greedy_cap_bounds_every_weight() -> None:
    """Approval is acyclic; random delegation follows chains and lets weights grow with
    n, while GreedyCap delegates one hop to voters who keep their vote, capped at C."""
    rng = np.random.default_rng(3)
    for n in (50, 500):
        p, knows = build_network("random", n, 0.3, 0.7, 4, rng)
        approved = approvals(p, knows, 0.1)
        assert all(np.all(p[a] >= p[i] + 0.1 - 1e-12) for i, a in enumerate(approved))
        local = random_delegation(approved, rng)
        assert np.all(local[local] == local)  # sinks keep their vote
        assert np.all(p[local] >= p - 1e-12)
        for cap in (2, 3, 5):
            g = greedy_cap(approved, cap, rng)
            assert np.all(g[g] == g)  # one hop: delegates' targets keep their vote
            assert np.bincount(g).max() <= cap
            moved = np.flatnonzero(g != np.arange(n))
            assert all(g[i] in approved[i] for i in moved)
    run = simulate(MODEL, None, {"steps": 3, "trials": 5}, seed=4)
    big = np.asarray(run.series["largest weight (random delegation)"][1:])
    assert big[-1] > big[0] and big[-1] > 3
    assert np.all(np.asarray(run.series["largest weight (GreedyCap)"][1:]) <= 3)
