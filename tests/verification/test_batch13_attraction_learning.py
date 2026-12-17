"""Verification of experience-weighted attraction learning (PM-301).

Source: Camerer, Ho, 'Experience-weighted Attraction Learning in Normal Form
Games' (Caltech Social Science Working Paper 1003, December 1997; Econometrica
67, 827 (1999)).  Checks: the logit choice rule (Eq. 10) in the first period;
whole runs against Eqs. 1 and 2 applied by hand to the play the run produced;
the exact distribution of three periods of play between two players; the two
special cases the source proves (weighted fictitious play, choice
reinforcement); and the steady-state level of Sec. 3.2.  The source's own
numbers are estimates from experimental data and cannot be recomputed here.
"""

from __future__ import annotations

import itertools
from collections import Counter
from typing import Any

import numpy as np
from scipy import stats

import unde
import unde.analytic as an
from unde.substrates.static import StaticGraph

G3 = np.array([[2.0, 0.0, 1.0], [1.0, 3.0, 0.0], [0.5, 1.0, 2.5]])


def _neighbours(g: StaticGraph) -> list[list[int]]:
    return [g.indices[g.indptr[i]:g.indptr[i + 1]].tolist() for i in range(g.n_nodes)]


def _history(g: StaticGraph, params: dict[str, Any], seed: int, periods: int) -> tuple[list[np.ndarray], list[Any]]:
    """Play of periods 1 .. periods + 1 and the runs stopped after 1 .. periods
    periods (a run with a higher step limit repeats the shorter one)."""
    runs = [unde.simulate("PM-301", g, params, seed=seed, max_steps=t) for t in range(1, periods + 1)]
    play = [runs[0].node["initial_state"], *(r.node["final_state"] for r in runs)]
    for r in runs:
        assert np.array_equal(r.node["initial_state"], play[0])
    return play, runs


def _attractions(r: Any, k: int) -> np.ndarray:
    return np.column_stack([r.node[f"attraction_{v}"] for v in range(k)])


def test_first_period_choices_follow_the_logit_rule() -> None:
    """Eq. 10: P_j(1) = exp(lambda A_j(0)) / sum_k exp(lambda A_k(0)).  The
    first-period strategies of 30,000 players are compared with these
    probabilities (chi-square, 0.1% level; fixed seed)."""
    n = 30_000
    first = (0.3, -0.2, 1.0)
    lam = 1.7
    r = unde.simulate("PM-301", unde.graphs.ring(n), {"payoffs": G3.ravel().tolist(), "sensitivity": lam,
                                                     "initial_attractions": first}, seed=2, max_steps=1)
    w = np.exp(lam * np.array(first))
    expected = w / w.sum()
    assert np.allclose(expected, an.attraction_choice_probabilities(first, lam))
    counts = np.bincount(r.node["initial_state"], minlength=3)
    assert stats.chisquare(counts, n * expected).pvalue > 1e-3
    assert r.series["strategy 0"][0] == counts[0] and counts.sum() == n
    # one number stands for equal attractions: a uniform first period
    flat = unde.simulate("PM-301", unde.graphs.ring(n), {"payoffs": G3.ravel().tolist(),
                                                        "initial_attractions": [0.7]}, seed=3, max_steps=1)
    assert stats.chisquare(np.bincount(flat.node["initial_state"], minlength=3)).pvalue > 1e-3


def test_attractions_follow_eqs_1_and_2_along_a_run() -> None:
    """Eqs. 1 and 2 applied here, player by player, to the play a run
    produced: N(t) = rho N(t-1) + 1 and A_j(t) = (phi N(t-1) A_j(t-1) +
    [delta + (1 - delta) I(j played)] pi_j) / N(t), pi_j being what strategy j
    earns against the neighbours' play of the period.  The attractions and
    the experience weight must agree after every period."""
    g = unde.graphs.random_regular(12, 3, seed=4)
    nbrs = _neighbours(g)
    phi, rho, delta, weight, first = 0.9, 0.5, 0.6, 2.3, np.array([0.5, 0.0, -0.5])
    params = {"payoffs": G3.ravel().tolist(), "phi": phi, "rho": rho, "delta": delta,
              "initial_experience": weight, "initial_attractions": first.tolist(), "sensitivity": 0.4}
    play, runs = _history(g, params, seed=6, periods=30)
    attr = np.tile(first, (12, 1))
    used = set()
    for t, r in enumerate(runs):
        now = play[t]
        used |= set(now.tolist())
        new = np.empty_like(attr)
        for i in range(12):
            earned = np.array([sum(G3[v, now[j]] for j in nbrs[i]) for v in range(3)])
            new[i], after = an.attraction_update(attr[i], weight, int(now[i]), earned, phi, rho, delta)
            by_hand = (phi * weight * attr[i] + np.where(np.arange(3) == now[i], 1.0, delta) * earned) / (
                rho * weight + 1.0)
            assert np.allclose(new[i], by_hand, rtol=1e-13)
        attr, weight = new, after
        assert np.allclose(_attractions(r, 3), attr, rtol=1e-12, atol=1e-14)
        assert abs(r.scalars["experience_weight"] - weight) < 1e-12 and r.scalars["periods"] == t + 1
        assert np.allclose([r.scalars[f"mean_attraction_strategy_{v}"] for v in range(3)], attr.mean(axis=0))
    assert used == {0, 1, 2}
    assert abs(weight - (rho**30 * 2.3 + (1 - rho**30) / (1 - rho))) < 1e-12


def test_play_of_three_periods_matches_exact_enumeration() -> None:
    """Two players joined by one link.  The probability of every history of
    three periods of play follows from Eqs. 1, 2 and 10 and is computed here
    by listing all 64 histories.  25,000 independent pairs are simulated at
    once (a network of separate links); the history of a pair is identified
    by its attractions after two periods and its play in the third.  Compared
    by chi-square over the 64 histories (0.1% level; fixed seed)."""
    payoff = np.array([[1.0, 0.0], [0.3, 2.0]])
    phi, rho, delta, weight, lam, first = 0.8, 0.4, 0.5, 1.5, 0.9, np.array([0.2, -0.1])
    exact: dict[tuple[Any, ...], float] = {}
    for h in itertools.product(range(2), repeat=6):  # (a1, b1, a2, b2, a3, b3)
        attr = [first.copy(), first.copy()]
        n_now, prob = weight, 1.0
        for t in range(3):
            mine, yours = h[2 * t], h[2 * t + 1]
            prob *= an.attraction_choice_probabilities(attr[0], lam)[mine]
            prob *= an.attraction_choice_probabilities(attr[1], lam)[yours]
            if t == 2:
                break
            attr[0], _ = an.attraction_update(attr[0], n_now, mine, payoff[:, yours], phi, rho, delta)
            attr[1], n_now = an.attraction_update(attr[1], n_now, yours, payoff[:, mine], phi, rho, delta)
        key = (*np.round(np.concatenate(attr), 9).tolist(), h[4], h[5])
        assert key not in exact  # every history leaves its own attractions
        exact[key] = prob
    assert abs(sum(exact.values()) - 1.0) < 1e-12 and len(exact) == 64

    pairs = 25_000
    g = StaticGraph.from_edges(2 * pairs, range(0, 2 * pairs, 2), range(1, 2 * pairs, 2))
    r = unde.simulate("PM-301", g, {"payoffs": payoff.ravel().tolist(), "phi": phi, "rho": rho, "delta": delta,
                                    "initial_experience": weight, "sensitivity": lam,
                                    "initial_attractions": first.tolist()}, seed=9, max_steps=2)
    a = _attractions(r, 2).reshape(pairs, 4)
    last = r.node["final_state"].reshape(pairs, 2)
    seen = Counter((*np.round(a[i], 9).tolist(), int(last[i, 0]), int(last[i, 1])) for i in range(pairs))
    assert set(seen) <= set(exact)
    keys = sorted(exact)
    expected = pairs * np.array([exact[key] for key in keys])
    assert expected.min() > 5.0
    assert stats.chisquare([seen.get(key, 0) for key in keys], expected).pvalue > 1e-3


def test_delta_one_and_equal_decays_give_weighted_fictitious_play() -> None:
    """Sec. 2.3 and the appendix (Proposition 1): with delta = 1, rho = phi
    and initial attractions equal to expected payoffs under prior counts, the
    attractions are the expected payoffs (Eq. 8) under beliefs that depreciate
    past counts of the others' joint play by phi and add one for the play
    observed (Eq. 6).  The beliefs are kept here as counts over the joint play
    of each player's two neighbours on a ring."""
    n, k, phi, prior_weight = 8, 3, 0.7, 1.8
    g = unde.graphs.ring(n)
    nbrs = _neighbours(g)
    profiles = list(itertools.product(range(k), repeat=2))
    value = np.array([[G3[v, a] + G3[v, b] for a, b in profiles] for v in range(k)])  # payoff of v
    counts = np.full((n, len(profiles)), prior_weight / len(profiles))  # a uniform prior of strength N(0)
    first = value @ (counts[0] / counts[0].sum())
    assert np.allclose(first, 2 * G3.mean(axis=1))
    params = {"payoffs": G3.ravel().tolist(), "phi": phi, "rho": phi, "delta": 1.0,
              "initial_experience": prior_weight, "initial_attractions": first.tolist(), "sensitivity": 0.5}
    play, runs = _history(g, params, seed=3, periods=25)
    for t, r in enumerate(runs):
        now = play[t]
        for i in range(n):
            seen = profiles.index((int(now[nbrs[i][0]]), int(now[nbrs[i][1]])))
            counts[i] *= phi
            counts[i, seen] += 1.0
        beliefs = counts / counts.sum(axis=1, keepdims=True)
        assert np.allclose(_attractions(r, k), beliefs @ value.T, rtol=1e-11)
        assert abs(r.scalars["experience_weight"] - counts[0].sum()) < 1e-12
        # expected payoffs stay within the range of the game's payoffs (two neighbours)
        assert _attractions(r, k).max() <= 2 * G3.max() and _attractions(r, k).min() >= 2 * G3.min()


def test_reinforcement_special_case_adds_received_payoffs() -> None:
    """Sec. 2.2 and the appendix (Proposition 2): with delta = 0, rho = 0 and
    N(0) = 1 the attractions are cumulative reinforcements, R_j(t) =
    phi R_j(t-1) + I(j played) x payoff received (Eq. 4): strategies not
    played are not reinforced at all."""
    g = unde.graphs.random_regular(10, 3, seed=1)
    nbrs = _neighbours(g)
    phi, first = 0.95, np.array([1.0, 1.0, 1.0])
    params = {"payoffs": G3.ravel().tolist(), "phi": phi, "rho": 0.0, "delta": 0.0,
              "initial_experience": 1.0, "initial_attractions": first.tolist(), "sensitivity": 0.2}
    play, runs = _history(g, params, seed=5, periods=30)
    reinforcement = np.tile(first, (10, 1))
    for t, r in enumerate(runs):
        now = play[t]
        reinforcement *= phi
        for i in range(10):
            reinforcement[i, now[i]] += sum(G3[now[i], now[j]] for j in nbrs[i])
        assert np.allclose(_attractions(r, 3), reinforcement, rtol=1e-12)
        assert r.scalars["experience_weight"] == 1.0


def test_constant_payoffs_reach_the_steady_state_level() -> None:
    """Sec. 3.2: 'steady-state attraction levels equal the ratio
    (1 - rho) / (1 - phi) times the steady-state average payoff'.  With a
    payoff that does not depend on play (every entry c, delta = 1) each
    strategy earns degree x c per period and the attraction follows the
    scalar recursion exactly; in the limit it is that ratio times degree x c:
    equal to the payoff when rho = phi, larger when rho < phi."""
    g = unde.graphs.random_regular(20, 4, seed=2)
    c = 0.75
    for phi, rho in ((0.8, 0.0), (0.6, 0.6), (0.9, 0.5)):
        r = unde.simulate("PM-301", g, {"payoffs": [c] * 4, "phi": phi, "rho": rho, "delta": 1.0,
                                        "initial_experience": 0.65, "initial_attractions": [3.0, -1.0]},
                          seed=1, max_steps=600)
        level = an.attraction_steady_state(4 * c, phi, rho)
        assert abs(level - 4 * c * (1 - rho) / (1 - phi)) < 1e-12
        assert np.allclose(_attractions(r, 2), level, rtol=1e-9)
        short = unde.simulate("PM-301", g, {"payoffs": [c] * 4, "phi": phi, "rho": rho, "delta": 1.0,
                                            "initial_experience": 0.65, "initial_attractions": [3.0, -1.0]},
                              seed=1, max_steps=7)
        attr, weight = np.array([3.0, -1.0]), 0.65
        for _ in range(7):
            attr, weight = (phi * weight * attr + 4 * c) / (rho * weight + 1), rho * weight + 1
        assert np.allclose(_attractions(short, 2), attr, rtol=1e-12)
