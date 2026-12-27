"""PM-416, recursive-incentive recruitment.

Checked against G. Pickard et al., 'Time critical social mobilization'
(arXiv 1008.3172v1, the preprint of Science 334 (2011) 509): the payments of
Fig. 1, Proposition 1 (never in deficit), the false-name reward, the
recruitment game and Theorem 1 / Corollary 1 of Appendix A, and the
recruitment data of Section 4.
"""

from __future__ import annotations

import math

import numpy as np

from unde import simulate
from unde.analytic_recruitment import (
    chain_payout,
    false_name_reward,
    prefers_recruiting,
    recruit_payoff,
)
from unde.engines.e6_recruitment import chain, payments
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-416")


def test_figure_1_payments() -> None:
    """Fig. 1: alpha_1 recruits 2, 5, 8; 8 recruits 6, who finds a balloon; 2 -> 3 -> 4, and
    4 finds the other. Finders get 2,000, alpha_8 and alpha_3 1,000, alpha_2 500, alpha_1 750;
    the surplus over two $4,000 tasks is 750."""
    parent = np.full(9, -1)
    for child, par in ((2, 1), (5, 1), (8, 1), (6, 8), (3, 2), (4, 3)):
        parent[child] = par
    assert chain(parent, 4) == [1, 2, 3, 4]
    rho = payments(parent, [6, 4], 4000.0)
    assert rho[6] == rho[4] == 2000 and rho[8] == rho[3] == 1000
    assert rho[2] == 500 and rho[1] == 750 and rho[5] == rho[7] == 0
    assert 8000 - rho.sum() == 750


def test_never_in_deficit() -> None:
    """Proposition 1: each task pays v (1 - 2^-r) <= v, so the total never exceeds the
    budget, here on simulated forests with deep chains (near-critical branching)."""
    for seed, m in ((1, 0.8), (2, 0.99), (3, 1.5)):
        run = simulate(MODEL, None, {"branching": m, "max_recruits": 20_000,
                                     "tasks": 50}, seed=seed)
        s = run.scalars
        assert 0 < s["paid"] <= s["budget"] and s["surplus"] >= 0
        parent, finders = run.events["parent"], run.events["finders"]
        want = sum(chain_payout(len(chain(parent, int(f))), 4000.0) for f in finders)
        assert math.isclose(s["paid"], want, rel_tol=1e-12)
    assert chain_payout(1, 4000.0) == 2000 and chain_payout(30, 1.0) < 1


def test_false_names_and_the_recruitment_game() -> None:
    """Section 3: m false identities in a chain earn sum v / 2^(l+1), tending to v. A.2: the
    five-node prisoner's dilemma (1/3, 1/4, 3/8, 3/10); Theorem 1 and Corollary 1: if no tree
    holds more than half the forest, everyone prefers to recruit."""
    assert false_name_reward(0, 4000) == 2000
    assert math.isclose(false_name_reward(3, 4000), 3750)
    assert 4000 - false_name_reward(40, 4000) < 1e-8
    assert math.isclose(recruit_payoff([], 3), 1 / 3)
    assert math.isclose(recruit_payoff([1], 4), 3 / 8)
    assert math.isclose(recruit_payoff([], 4), 1 / 4)
    assert math.isclose(recruit_payoff([1], 5), 3 / 10)
    run = simulate(MODEL, None, {}, seed=4)
    parent, tree = run.events["parent"], run.events["tree"]
    n = parent.size
    assert np.bincount(tree).max() <= n / 2
    checked = 0
    for a in np.flatnonzero(np.bincount(parent[parent >= 0], minlength=n)):
        desc, frontier = [], [a]
        while frontier:
            nxt = [int(c) for f in frontier for c in np.flatnonzero(parent == f)]
            desc.append(len(nxt))
            frontier = nxt
        shape = desc[:-1]
        assert prefers_recruiting(shape, n - sum(shape))
        checked += 1
        if checked >= 60:
            break
    assert checked >= 30


def test_branching_at_the_data_reproduces_the_forest() -> None:
    """Section 4: with 845 roots and the measured branching (mean 0.80, tail 1.69), the forest
    has almost 4,400 people, branching about 0.93 and attrition about 56% once single-node
    trees are left out, a largest tree of hundreds and depth around 14."""
    stats = [simulate(MODEL, None, {}, seed=s).scalars for s in range(10, 16)]
    mean = {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}
    assert 3000 < mean["recruited"] < 5500
    assert abs(mean["branching_multi"] - 0.93) < 0.07
    assert abs(mean["attrition_multi"] - 0.56) < 0.05
    assert 8 <= mean["deepest_tree"] <= 25 and 150 < mean["largest_tree"] < 2000
    assert abs(mean["branching_all"] - 0.80) < 0.06
