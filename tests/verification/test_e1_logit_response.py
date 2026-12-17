"""Verification of PM-114 Logit response dynamics (matrix-game rule of engine
E1, log-linear procedure).

Source: Blume, 'The Statistical Mechanics of Strategic Interaction', Games and
Economic Behavior 5, 387 (1993).  Every player revises at the moments of a
Poisson clock of rate 1 and then picks strategy v with probability
proportional to exp(beta x sum over neighbours of G(v, neighbour's strategy))
(Eq. 2.3).  For a payoff matrix with a potential the stationary distribution
is the Gibbs state of Eqs. 6.1 and 6.3.

The checks compare the engine with (a) the Markov chain of the rule built
here from Eq. 2.3 alone, solved exactly on small networks (stationary
distribution and distribution at a finite time), (b) the Gibbs formula of the
source, and (c) the exact transfer-matrix solution on a ring.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import linalg, stats

import unde
from unde import analytic
from unde.engines import engine_for
from unde.engines.rng import derive_seeds
from unde.run.config import InitSpec, StopSpec
from unde.substrates import ring
from unde.substrates.static import StaticGraph

SPEC = unde.models.get("PM-114")
ENGINE: Any = engine_for("E1", SPEC.rule)

# the source's matrices
SEC_5_4 = (1.0, 0.0, 0.0, 2.0)          # Sec. 5.4 (Example 5.1 with x = 2)
EXAMPLE_5_3 = (5.0, 0.0, 3.0, 4.0)      # Example 5.3
ROCK_SCISSORS_PAPER = (1.0, 0.0, 2.0, 2.0, 1.0, 0.0, 0.0, 2.0, 1.0)  # Example 4.1: no potential
# a three-strategy matrix with a potential: the symmetric matrix with rows (2, 0.5, -1), (0.5, 1, 0.3),
# (-1, 0.3, 1.5) plus (0.2, -0.4, 0.1) added to its rows and (0.3, 0, -0.6) to its columns
POTENTIAL_3 = (2.5, 0.7, -1.4, 0.4, 0.6, -0.7, -0.6, 0.4, 1.0)


def _kite() -> StaticGraph:
    """Four nodes: a triangle with a pendant node (nodes differ in their number of neighbours)."""
    return StaticGraph.from_edges(4, [0, 1, 2, 2], [1, 2, 0, 3])


def _path3() -> StaticGraph:
    return StaticGraph.from_edges(3, [0, 1], [1, 2])


def _neighbours(g: StaticGraph) -> list[list[int]]:
    return [[int(v) for v in g.indices[g.indptr[u]:g.indptr[u + 1]]] for u in range(g.n_nodes)]


def _generator(g: StaticGraph, payoffs: tuple[float, ...], beta: float) -> NDArray[np.float64]:
    """Rate matrix of the strategy revision process, from the source's Sec. 2
    alone: every player revises at rate 1 and then takes strategy v with the
    probability of Eq. 2.3.  Configuration c has node i on (c // K^i) % K."""
    k = round(math.sqrt(len(payoffs)))
    gm = np.asarray(payoffs).reshape(k, k)
    n = g.n_nodes
    nb = _neighbours(g)
    q = np.zeros((k ** n, k ** n))
    for c in range(k ** n):
        conf = [(c // k ** i) % k for i in range(n)]
        for s in range(n):
            weight = [math.exp(beta * sum(gm[v, conf[t]] for t in nb[s])) for v in range(k)]
            for v in range(k):
                if v != conf[s]:
                    q[c, c + (v - conf[s]) * k ** s] += weight[v] / sum(weight)
        q[c, c] = -q[c].sum()
    return q


def _stationary(q: NDArray[np.float64]) -> NDArray[np.float64]:
    a = np.vstack([q.T, np.ones(q.shape[0])])
    rhs = np.zeros(q.shape[0] + 1)
    rhs[-1] = 1.0
    out: NDArray[np.float64] = np.linalg.lstsq(a, rhs, rcond=None)[0]
    return out


def _final_configurations(g: StaticGraph, params: dict[str, Any], init: InitSpec, time: float,
                          runs: int, seed: int) -> NDArray[np.int64]:
    compiled = ENGINE.compile(SPEC, g, SPEC.resolve_params(params))
    k = compiled.data["k"]
    power = k ** np.arange(g.n_nodes)
    out = np.empty(runs, np.int64)
    for r, s in enumerate(derive_seeds(seed, runs)):
        state = ENGINE.initialise(compiled, init, int(s))
        assert ENGINE.advance(state, StopSpec(max_time=time, max_steps=10_000)) == "time-limit"
        out[r] = int(state.codes.astype(np.int64) @ power)
    return out


def _chi_square_p(observed: NDArray[np.int64], expected: NDArray[np.float64]) -> float:
    """p-value of a chi-square test of counts against probabilities; cells
    with an expected count below 5 are pooled."""
    exp = expected * observed.sum()
    small = exp < 5.0
    obs_cells = [*observed[~small], observed[small].sum()] if small.any() else list(observed)
    exp_cells = [*exp[~small], exp[small].sum()] if small.any() else list(exp)
    return float(stats.chisquare(obs_cells, exp_cells).pvalue)


@pytest.mark.parametrize(("graph", "payoffs", "beta"), [
    pytest.param(_kite, SEC_5_4, 0.6, id="potential-two-strategies"),
    pytest.param(_path3, POTENTIAL_3, 0.7, id="potential-three-strategies"),
    pytest.param(_path3, ROCK_SCISSORS_PAPER, 0.8, id="rock-scissors-paper"),
])
def test_stationary_distribution_matches_the_exact_markov_chain(
        graph: Any, payoffs: tuple[float, ...], beta: float) -> None:
    g = graph()
    exact = _stationary(_generator(g, payoffs, beta))
    assert np.all(exact > 0) and abs(exact.sum() - 1.0) < 1e-10
    # 60 time units from a random start: the slowest mode of these chains has decayed by far
    q = _generator(g, payoffs, beta)
    gap = -np.sort(np.linalg.eigvals(q).real)[-2]
    assert math.exp(-gap * 60.0) < 1e-6
    final = _final_configurations(g, {"payoffs": payoffs, "beta": beta, "start": "uniform"},
                                  InitSpec(), 60.0, 6000, seed=11)
    counts = np.bincount(final, minlength=exact.size)
    assert _chi_square_p(counts, exact) > 0.01
    # and cell by cell, within 4.5 standard errors
    se = np.sqrt(exact * (1 - exact) / 6000)
    assert np.all(np.abs(counts / 6000 - exact) < 4.5 * se)


def test_gibbs_distribution_of_the_source_is_stationary_exactly_for_games_with_a_potential() -> None:
    for g, payoffs, beta in ((_kite(), SEC_5_4, 0.6), (_kite(), EXAMPLE_5_3, 0.3),
                             (_path3(), POTENTIAL_3, 0.7), (ring(5), (0.0, 1.0, 1.0, 0.0), 1.1)):
        gibbs = analytic.logit_stationary_distribution(g, payoffs, beta)
        q = _generator(g, payoffs, beta)
        assert np.allclose(gibbs @ q, 0.0, atol=1e-12)
        assert np.allclose(gibbs, _stationary(q), atol=1e-10)
        # detailed balance: the process is reversible with respect to the Gibbs state
        flow = gibbs[:, None] * q
        assert np.allclose(flow, flow.T, atol=1e-12)
    # every two-strategy game has a potential (Sec. 6.1); rock-scissors-paper has none (Sec. 6.1,
    # the discussion of Example 4.1), and there the chain is not reversible
    assert analytic.matrix_game_potential((0.3, -2.0, 7.0, 1.0)) is not None
    assert analytic.matrix_game_potential(ROCK_SCISSORS_PAPER) is None
    with pytest.raises(ValueError, match="no potential"):
        analytic.logit_stationary_distribution(_path3(), ROCK_SCISSORS_PAPER, 0.8)
    q = _generator(_path3(), ROCK_SCISSORS_PAPER, 0.8)
    flow = _stationary(q)[:, None] * q
    assert not np.allclose(flow, flow.T, atol=1e-6)
    # the dimension of the set of n x n matrices with a potential is (n^2 + 3n - 2)/2 (Sec. 6.1):
    # column shifts (n) + symmetric matrices with zero column sums (n(n-1)/2) + row terms with
    # zero sum (n - 1)
    for n in (2, 3, 4):
        assert n + n * (n - 1) // 2 + (n - 1) == (n * n + 3 * n - 2) // 2


def test_distribution_at_a_finite_time_matches_the_matrix_exponential() -> None:
    """Checks the clock (one revision per player per unit of time) as well as
    the choice rule: the distribution over configurations at time 0.8, from
    one fixed start, against exp(Q t)."""
    g, beta, time = _kite(), 0.9, 0.8
    q = _generator(g, EXAMPLE_5_3, beta)
    start = 2 ** 2  # node 2 (the centre) on strategy 1, the others on strategy 0
    exact = linalg.expm(q * time)[start]
    final = _final_configurations(g, {"payoffs": EXAMPLE_5_3, "beta": beta},
                                  InitSpec(mode="nodes", nodes=[2]), time, 8000, seed=5)
    counts = np.bincount(final, minlength=16)
    assert _chi_square_p(counts, exact) > 0.01
    # the start itself survives with a probability that pins down the revision rate
    stay = exact[start]
    assert abs(counts[start] / 8000 - stay) < 4.5 * math.sqrt(stay * (1 - stay) / 8000)
    # with half or twice the rate the same count would be far off
    for factor in (0.5, 2.0):
        other = linalg.expm(q * time * factor)[start][start]
        assert abs(counts[start] / 8000 - other) > 10 * math.sqrt(stay * (1 - stay) / 8000)


def _batch_shares(g: StaticGraph, params: dict[str, Any], burn: float, block: float, blocks: int,
                  seed: int) -> NDArray[np.float64]:
    """Share of node-time on strategy 1 in consecutive blocks of one long run."""
    compiled = ENGINE.compile(SPEC, g, SPEC.resolve_params(params))
    state = ENGINE.initialise(compiled, InitSpec(), seed)
    ENGINE.advance(state, StopSpec(max_time=burn, max_steps=10**7))
    out = np.empty(blocks)
    before = state.data["occupancy"][1]
    for b in range(blocks):
        ENGINE.advance(state, StopSpec(max_time=burn + (b + 1) * block, max_steps=10**7))
        now = state.data["occupancy"][1]
        out[b] = (now - before) / (g.n_nodes * block)
        before = now
    return out


@pytest.mark.parametrize("beta", [0.5, 1.0])
def test_ring_shares_match_the_transfer_matrix(beta: float) -> None:
    """Example 5.1 of the source on a ring (its d = 1): the stationary
    probability of the second strategy ('down') for x = 2 and, by symmetry,
    exactly 1/2 for x = 1."""
    n = 40
    for payoffs, seed in ((SEC_5_4, 3), ((1.0, 0.0, 0.0, 1.0), 4)):
        exact = float(analytic.logit_ring_shares(n, payoffs, beta)[1])
        # the transfer-matrix value against the full Gibbs sum on a ring small enough to list
        small = analytic.logit_stationary_distribution(ring(8), payoffs, beta)
        on_one = (np.arange(2 ** 8) % 2 == 1)
        assert abs(small[on_one].sum() - analytic.logit_ring_shares(8, payoffs, beta)[1]) < 1e-12
        shares = _batch_shares(ring(n), {"payoffs": payoffs, "beta": beta, "start": "uniform"},
                               burn=200.0, block=400.0, blocks=30, seed=seed)
        se = shares.std(ddof=1) / math.sqrt(shares.size)
        assert abs(shares.mean() - exact) < 4.0 * se, (shares.mean(), exact, se)
        assert se < 0.02
        if payoffs[3] == 1.0:
            assert abs(exact - 0.5) < 1e-12
        else:
            assert exact > 0.6


def test_risk_dominant_strategy_is_selected_as_beta_grows() -> None:
    """Theorem 5.3 with the matrices of Sec. 5.4 and Example 5.3: the
    risk-dominant strategy (in Example 5.3 not the one that pays most) takes
    over as beta grows.  The exact ring values rise to 1; the engine, started
    with all nodes but one on the other strategy, agrees with them."""
    assert analytic.risk_dominant_strategy(SEC_5_4) == 1
    assert analytic.risk_dominant_strategy(EXAMPLE_5_3) == 1  # strategy 0 pays 5 > 4 but is riskier
    assert analytic.risk_dominant_strategy((1.0, 0.0, 0.0, 1.0)) is None
    n = 30
    for payoffs in (SEC_5_4, EXAMPLE_5_3):
        exact = [float(analytic.logit_ring_shares(n, payoffs, b)[1]) for b in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)]
        assert abs(exact[0] - 0.5) < 1e-12 and exact[-1] > 1 - 1e-6
        assert all(a < b for a, b in pairwise(exact[:-1])) and exact[-1] >= exact[-2]
    beta = 0.5
    exact = float(analytic.logit_ring_shares(n, EXAMPLE_5_3, beta)[1])
    assert exact > 0.9
    compiled = ENGINE.compile(SPEC, ring(n), SPEC.resolve_params({"payoffs": EXAMPLE_5_3, "beta": beta}))
    on_one = []
    for s in derive_seeds(8, 300):
        state = ENGINE.initialise(compiled, InitSpec(mode="nodes", nodes=[0]), int(s))
        assert state.codes.sum() == 1  # 29 of 30 nodes start on strategy 0
        ENGINE.advance(state, StopSpec(max_time=150.0, max_steps=10**6))
        on_one.append(state.codes.mean())
    runs = np.asarray(on_one)
    assert abs(runs.mean() - exact) < 4.0 * runs.std(ddof=1) / math.sqrt(runs.size)


def test_two_strategy_selection_probabilities_and_the_misprinted_sign() -> None:
    """Sec. 5.1 rewrites Eq. 2.3 for two strategies with the constants
    a = (g11 + g12 - g21 - g22)/4 and b = (g11 + g22 - g21 - g12)/4.  With the
    source's labels (0 for the first row) the displayed formula has the wrong
    sign in front of b; the corrected one is Eq. 2.3."""
    rng = np.random.default_rng(0)
    worst_printed = 0.0
    for _ in range(200):
        g = rng.normal(size=(2, 2))
        beta = float(rng.uniform(0.1, 2.0))
        degree = int(rng.integers(1, 7))
        on_one = int(rng.integers(0, degree + 1))  # neighbours on strategy 1; phi(t) = 1 for them
        a = (g[0, 0] + g[0, 1] - g[1, 0] - g[1, 1]) / 4
        b = (g[0, 0] + g[1, 1] - g[1, 0] - g[0, 1]) / 4
        spins = 2 * on_one - degree  # sum over neighbours of (2 phi(t) - 1)
        p0 = analytic.logit_choice_probabilities(g, [degree - on_one, on_one], beta)[0]
        corrected = 1.0 / (1.0 + math.exp(-2 * beta * (a * degree - b * spins)))
        printed = 1.0 / (1.0 + math.exp(-2 * beta * (a * degree + b * spins)))
        assert abs(p0 - corrected) < 1e-12
        worst_printed = max(worst_printed, abs(p0 - printed))
    assert worst_printed > 0.5
    # Sec. 5.4: for rows (1, 0), (0, 2) the definition gives a = -1/4 (printed: 1/4) and b = 3/4;
    # Example 5.3: a = -1/2, b = 3/2 (as printed)
    assert ((1 + 0 - 0 - 2) / 4, (1 + 2 - 0 - 0) / 4) == (-0.25, 0.75)
    assert ((5 + 0 - 3 - 4) / 4, (5 + 4 - 3 - 0) / 4) == (-0.5, 1.5)
    # the engine reads the payoff vector row by row
    pair = StaticGraph.from_edges(2, [0], [1])
    compiled = ENGINE.compile(SPEC, pair, SPEC.resolve_params({"payoffs": EXAMPLE_5_3, "beta": 0.4}))
    assert np.array_equal(compiled.data["payoff"], [[5.0, 0.0], [3.0, 4.0]])
