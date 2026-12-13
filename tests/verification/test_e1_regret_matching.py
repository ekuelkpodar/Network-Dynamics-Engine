"""Verification of PM-303 Regret matching (matrix-game rule of engine E1,
regret-matching procedure).

Source: Hart and Mas-Colell, 'A Simple Adaptive Procedure Leading to
Correlated Equilibrium', Econometrica 68, 1127 (2000).  After t periods a
player who last played j switches to k with probability R_t(j, k) / mu, where
R_t(j, k) is the positive part of D_t(j, k), the average over the t periods
of [payoff with k in place of j - payoff obtained] in the periods in which j
was played (Eqs. 2.1 and 2.2).  Main Theorem: the empirical distribution of
play converges to the set of correlated equilibria, which by the Proposition
of Sec. 3 is the same as all regrets tending to 0.

The checks compare the engine with (a) closed-form switching probabilities
after one period, (b) an exact enumeration of all histories of four periods
done here from the definitions, (c) regrets recomputed from the recorded
play, and (d) the limits the theorem states.
"""

from __future__ import annotations

import math
from itertools import product
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import optimize, stats

import unde
from unde import analytic
from unde.engines import engine_for
from unde.engines.rng import derive_seeds
from unde.run.config import InitSpec, StopSpec
from unde.substrates.static import StaticGraph

SPEC = unde.models.get("PM-303")
ENGINE: Any = engine_for("E1", SPEC.rule)

CHICKEN = (6.0, 2.0, 7.0, 0.0)
COORDINATION = (1.0, 0.0, 0.0, 1.0)  # the 2 x 2 coordination game of the source's Sec. 4 (h)
ROCK_SCISSORS_PAPER = (0.0, -1.0, 1.0, 1.0, 0.0, -1.0, -1.0, 1.0, 0.0)
THREE = (1.0, 4.0, -2.0, 0.5, 0.0, 3.0, 2.0, -1.0, 1.5)  # an arbitrary three-strategy matrix


def _pair() -> StaticGraph:
    return StaticGraph.from_edges(2, [0], [1])


def _kite() -> StaticGraph:
    """Four nodes: a triangle with a pendant node."""
    return StaticGraph.from_edges(4, [0, 1, 2, 2], [1, 2, 0, 3])


def _compiled(g: StaticGraph, **params: Any) -> Any:
    return ENGINE.compile(SPEC, g, SPEC.resolve_params(params))


def _play(compiled: Any, init: InitSpec, seed: int, periods: int) -> tuple[NDArray[np.int64], Any]:
    """Run step by step; row t of the result is the play of period t + 1."""
    state = ENGINE.initialise(compiled, init, seed)
    history = np.empty((periods + 1, compiled.graph.n_nodes), np.int64)
    history[0] = state.codes
    for t in range(periods):
        why = ENGINE.advance(state, StopSpec(max_steps=t + 1))
        history[t + 1] = state.codes
        if why == "absorbed":
            history[t + 2:] = state.codes
            break
    return history, state


def _differences(g: StaticGraph, payoff: NDArray[np.float64], history: NDArray[np.int64]) -> NDArray[np.float64]:
    """D_t(j, k) of Eq. 2.1b for every player, from the play of periods 1..t
    (the rows of ``history``), computed from the definition: the player's
    payoff is the sum over its neighbours of G[own strategy, neighbour's]."""
    t, n = history.shape
    k = payoff.shape[0]
    d = np.zeros((n, k, k))
    for i in range(n):
        nb = g.indices[g.indptr[i]:g.indptr[i + 1]]
        for tau in range(t):
            j = history[tau, i]
            got = sum(payoff[j, history[tau, m]] for m in nb)
            for alt in range(k):
                d[i, j, alt] += sum(payoff[alt, history[tau, m]] for m in nb) - got
    return d / t


def test_first_switch_has_the_probabilities_of_eq_2_2() -> None:
    """Two players, the coordination game, started on different strategies.
    After period 1 each has D_1 = 1 for the other strategy, so each switches
    with probability 1/mu, independently; mu = inertia x 1."""
    for inertia in (1.5, 4.0):
        compiled = _compiled(_pair(), payoffs=COORDINATION, inertia=inertia)
        assert compiled.data["mu"] == inertia * analytic.regret_matching_inertia_bound(COORDINATION, 1)
        assert analytic.regret_matching_inertia_bound(COORDINATION, 1) == 1.0
        runs = 20_000
        counts = np.zeros(4, np.int64)
        for s in derive_seeds(3, runs):
            state = ENGINE.initialise(compiled, InitSpec(mode="nodes", nodes=[0]), int(s))
            assert list(state.codes) == [1, 0]
            ENGINE.advance(state, StopSpec(max_steps=1))
            counts[2 * int(state.codes[0] != 1) + int(state.codes[1] != 0)] += 1
        p = 1.0 / inertia
        exact = np.array([(1 - p) ** 2, (1 - p) * p, p * (1 - p), p * p])
        assert np.all(np.abs(counts / runs - exact) < 4.5 * np.sqrt(exact * (1 - exact) / runs))
        assert stats.chisquare(counts, exact * runs).pvalue > 0.01


def _enumerate(payoff: NDArray[np.float64], mu: float, start: tuple[int, int], periods: int) -> dict[tuple[int, int], float]:
    """Exact distribution of the play of two players in period ``periods``,
    by following every history; the switching probabilities are computed from
    Eqs. 2.1b, 2.1c and 2.2 over the whole history each time."""
    k = payoff.shape[0]
    histories: dict[tuple[tuple[int, int], ...], float] = {(start,): 1.0}
    for t in range(1, periods):
        nxt: dict[tuple[tuple[int, int], ...], float] = {}
        for hist, prob in histories.items():
            choice = []
            for i in (0, 1):
                j = hist[-1][i]
                regret = [max(sum(payoff[alt, h[1 - i]] - payoff[j, h[1 - i]] for h in hist if h[i] == j) / t, 0.0)
                          for alt in range(k)]
                p = [r / mu for r in regret]
                p[j] = 1.0 - sum(p[a] for a in range(k) if a != j)
                assert p[j] > 0.0
                choice.append(p)
            for a, b in product(range(k), repeat=2):
                w = prob * choice[0][a] * choice[1][b]
                if w > 0.0:
                    key = (*hist, (a, b))
                    nxt[key] = nxt.get(key, 0.0) + w
        histories = nxt
    out: dict[tuple[int, int], float] = {}
    for hist, prob in histories.items():
        out[hist[-1]] = out.get(hist[-1], 0.0) + prob
    return out


@pytest.mark.parametrize(("payoffs", "inertia"), [
    pytest.param(ROCK_SCISSORS_PAPER, 1.25, id="rock-scissors-paper"),
    pytest.param(THREE, 2.0, id="three-strategies"),
])
def test_play_after_four_periods_matches_exact_enumeration(payoffs: tuple[float, ...], inertia: float) -> None:
    payoff = np.asarray(payoffs).reshape(3, 3)
    compiled = _compiled(_pair(), payoffs=payoffs, inertia=inertia)
    exact = _enumerate(payoff, compiled.data["mu"], (1, 0), 4)
    assert abs(sum(exact.values()) - 1.0) < 1e-12 and len(exact) >= 4
    runs = 30_000
    counts: dict[tuple[int, int], int] = {}
    for s in derive_seeds(17, runs):
        state = ENGINE.initialise(compiled, InitSpec(mode="nodes", nodes=[0]), int(s))
        ENGINE.advance(state, StopSpec(max_steps=3))
        key = (int(state.codes[0]), int(state.codes[1]))
        counts[key] = counts.get(key, 0) + 1
    assert set(counts) <= set(exact)
    cells = sorted(exact)
    observed = np.array([counts.get(c, 0) for c in cells])
    expected = np.array([exact[c] for c in cells])
    assert np.all(np.abs(observed / runs - expected) < 4.5 * np.sqrt(expected * (1 - expected) / runs))
    big = expected * runs >= 5
    pooled_obs = [*observed[big], observed[~big].sum()] if (~big).any() else list(observed)
    pooled_exp = [*(expected[big] * runs), expected[~big].sum() * runs] if (~big).any() else list(expected * runs)
    assert stats.chisquare(pooled_obs, pooled_exp).pvalue > 0.01


def test_regrets_equal_their_definition_and_the_correlated_equilibrium_gap() -> None:
    # four players with different numbers of neighbours, three strategies
    g = _kite()
    payoff = np.asarray(THREE).reshape(3, 3)
    compiled = _compiled(g, payoffs=THREE, start="uniform")
    state = ENGINE.initialise(compiled, InitSpec(), 9)
    history = [state.codes.astype(np.int64)]
    for t in range(1, 121):
        ENGINE.advance(state, StopSpec(max_steps=t))
        if t in (1, 2, 7, 40, 120):
            d = _differences(g, payoff, np.asarray(history))
            assert np.allclose(state.data["sums"] / t, d, atol=1e-9)
            assert abs(ENGINE.scalars(state)["largest_regret"] - max(float(d.max()), 0.0)) < 1e-9
        history.append(state.codes.astype(np.int64))
    # two players: the same numbers are the correlated-equilibrium inequalities evaluated at the
    # empirical distribution of play (the identity in the proof of the Proposition of Sec. 3)
    compiled = _compiled(_pair(), payoffs=ROCK_SCISSORS_PAPER, start="uniform")
    play, state = _play(compiled, InitSpec(), 4, 500)
    joint = np.zeros((3, 3))
    np.add.at(joint, (play[:500, 0], play[:500, 1]), 1.0 / 500)
    gap = analytic.two_player_regrets(joint, ROCK_SCISSORS_PAPER)
    assert np.allclose(gap, state.data["sums"] / 500, atol=1e-9)
    assert abs(ENGINE.scalars(state)["largest_regret"] - gap.max()) < 1e-9


def _correlated_equilibrium_range(payoff: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Smallest and largest probability of every profile over the correlated
    equilibria of the two-player game with this matrix (linear programmes
    over the definition of Sec. 2)."""
    k = payoff.shape[0]
    rows = []
    for j in range(k):
        for alt in range(k):
            if alt != j:
                first = np.zeros((k, k))
                first[j, :] = payoff[alt, :] - payoff[j, :]
                second = np.zeros((k, k))
                second[:, j] = payoff[alt, :] - payoff[j, :]
                rows += [first.ravel(), second.ravel()]
    a_ub, b_ub = np.asarray(rows), np.zeros(len(rows))
    a_eq, b_eq = np.ones((1, k * k)), np.ones(1)
    low, high = np.empty(k * k), np.empty(k * k)
    for cell in range(k * k):
        c = np.zeros(k * k)
        c[cell] = 1.0
        low[cell] = optimize.linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=(0, 1)).fun
        high[cell] = -optimize.linprog(-c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=(0, 1)).fun
    return low.reshape(k, k), high.reshape(k, k)


def test_regrets_vanish_as_the_main_theorem_states() -> None:
    """Rock-scissors-paper between two players has no equilibrium in pure
    strategies, so play never settles.  Its only correlated equilibrium is the
    uniform distribution over the nine profiles (shown here by linear
    programming), so the Main Theorem says that the frequencies of play tend
    to 1/9 each and all regrets to 0.  The theorem gives limits, not rates,
    so what is asserted is the fall from 100 to 100 000 periods, and bounds at
    100 000 periods of twice the largest values measured over six seeds when
    the test was written (largest regret 0.031 to 0.051; largest deviation of
    a frequency from 1/9 0.017 to 0.034; payoffs are -1, 0 and 1)."""
    payoff = np.asarray(ROCK_SCISSORS_PAPER).reshape(3, 3)
    low, high = _correlated_equilibrium_range(payoff)
    assert np.allclose(low, 1 / 9, atol=1e-7) and np.allclose(high, 1 / 9, atol=1e-7)
    compiled = _compiled(_pair(), payoffs=ROCK_SCISSORS_PAPER, start="uniform")
    for seed in (1, 2):
        play, state = _play(compiled, InitSpec(), seed, 100_000)
        t, series, *_ = ENGINE.summarise(state)
        regret = series["largest regret"]
        assert t[-1] == 100_000 and ENGINE.scalars(state)["settled"] == 0
        assert regret[100_000] < 0.1
        assert regret[100_000] < regret[10_000] < regret[1000] < regret[100]
        assert regret[100_000] < regret[100] / 3
        deviation = {}
        for periods in (100, 100_000):
            joint = np.zeros((3, 3))
            np.add.at(joint, (play[:periods, 0], play[:periods, 1]), 1.0 / periods)
            deviation[periods] = float(np.abs(joint - 1 / 9).max())
        assert deviation[100_000] < 0.07
        assert deviation[100_000] < deviation[100] / 3


def test_coordination_game_settles_on_a_pure_equilibrium() -> None:
    """Sec. 4 (h): in the 2 x 2 coordination game started on different
    strategies, the chance of staying put lets the players leave the cycle of
    mis-coordination; comment 4 of Sec. 2: play that converges does so to an
    equilibrium in pure strategies.  Every run must end with both players on
    the same strategy and no regret from it.

    Two exact probabilities, p = 1/mu being the switching probability after
    period 1.  If exactly one player switches after period 1 (probability
    2 p (1 - p)) they agree in period 2 and neither has a positive regret
    (0 for the one who stayed, -1/2 for the other): settled after 2 periods.
    If both switch (p^2) each has regret 1/2 after period 2; if then exactly
    one switches (2 (p/2) (1 - p/2)) they agree in period 3 with regrets 0:
    settled after 3 periods.  If neither switches after period 1 they cannot
    be settled after 3 periods (whoever stays keeps a regret of 1/3)."""
    inertia = 2.5
    p = 1.0 / inertia
    compiled = _compiled(_pair(), payoffs=COORDINATION, inertia=inertia)
    runs = 8000
    settled_at = np.empty(runs)
    for r, s in enumerate(derive_seeds(2, runs)):
        state = ENGINE.initialise(compiled, InitSpec(mode="nodes", nodes=[1]), int(s))
        assert list(state.codes) == [0, 1]
        assert ENGINE.advance(state, StopSpec(max_steps=10_000)) == "absorbed"
        out = ENGINE.scalars(state)
        assert out["settled"] == 1 and state.codes[0] == state.codes[1]
        sums = state.data["sums"]
        assert all(sums[i, state.codes[i]].max() <= 0.0 for i in (0, 1))
        settled_at[r] = out["settled_period"]
    assert settled_at.min() == 2
    for periods, exact in ((2, 2 * p * (1 - p)), (3, p ** 3 * (1 - p / 2))):
        assert abs(np.mean(settled_at == periods) - exact) < 4.5 * math.sqrt(exact * (1 - exact) / runs)
