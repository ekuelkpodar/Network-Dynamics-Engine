"""Verification of PM-212 Polya urn contagion (urn rule of engine E1).

Source: Hayhoe, Alajaji, Gharesifard, 'A Polya contagion model for networks',
IEEE Trans. Control Netw. Syst. 5, 1998 (2018), read as arXiv:1705.02239v3.
Node i draws red at step n with probability S_{i,n-1}, the share of red balls
in the urns of i and its neighbours pooled (Eqs. 2-3); all nodes draw at once;
a red draw adds Δ_r red balls to the node's own urn, a black draw Δ_b black.
"""

from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np
import pytest
from numpy.typing import NDArray

from unde import analytic, models, simulate
from unde.engines import engine_for
from unde.engines.e1_urn import add_draws, draw_probabilities
from unde.engines.rng import derive_seeds
from unde.run.config import InitSpec, StopSpec
from unde.substrates import complete, path, ring, star
from unde.substrates.static import StaticGraph

Floats = NDArray[np.float64]
History = tuple[tuple[int, ...], ...]


def _histories_with_engine_update(g: StaticGraph, red: list[float], black: list[float], add_red: float,
                                  add_black: float, steps: int) -> dict[History, float]:
    """Probability of every history of draws (one tuple of 0/1 per step), by
    driving the engine's two update functions with each prescribed history.
    No random numbers are involved."""
    adjacency = g.to_scipy()
    n = g.n_nodes
    out: dict[History, float] = {}

    def walk(history: History, r: Floats, t: Floats, weight: float) -> None:
        if len(history) == steps:
            out[history] = weight
            return
        chance = draw_probabilities(adjacency, r, t)
        for z in itertools.product((0, 1), repeat=n):
            drew = np.asarray(z, np.bool_)
            w = weight * float(np.prod(np.where(drew, chance, 1.0 - chance)))
            r2, t2 = r.copy(), t.copy()
            add_draws(r2, t2, drew, add_red, add_black)
            walk((*history, z), r2, t2, w)

    r0 = np.asarray(red, np.float64)
    walk((), r0, r0 + np.asarray(black, np.float64), 1.0)
    return out


def _histories_from_eq_3(neighbours: list[list[int]], red: list[int], black: list[int], add_red: int,
                         add_black: int, steps: int, memory: int = 0) -> dict[History, Fraction]:
    """The same from the source's formulas alone, in exact fractions, sharing
    nothing with the engine: the chance of red for node i at step n is
    (R-bar_i + sum over j in N'_i and past steps t of Z_jt Δ_r) / (sum over
    j in N'_i of X_j,n-1) (Eqs. 1, 3); with memory M only the last M steps
    count (Proposition 3.3)."""
    n = len(red)
    out: dict[History, Fraction] = {}

    def chance(i: int, history: History) -> Fraction:
        recent = history[-memory:] if memory else history
        num = Fraction(0)
        den = Fraction(0)
        for j in [i, *neighbours[i]]:
            reds = sum(z[j] for z in recent)
            num += red[j] + add_red * reds
            den += red[j] + black[j] + add_red * reds + add_black * (len(recent) - reds)
        return num / den

    def walk(history: History, weight: Fraction) -> None:
        if len(history) == steps:
            out[history] = weight
            return
        p = [chance(i, history) for i in range(n)]
        for z in itertools.product((0, 1), repeat=n):
            w = weight
            for i in range(n):
                w *= p[i] if z[i] else 1 - p[i]
            walk((*history, z), w)

    walk((), Fraction(1))
    return out


def _prob(histories: dict[History, float], event: list[tuple[int, int]]) -> float:
    """P(node i drew red at step t for every (i, t) in ``event``); steps count from 1."""
    return float(sum(w for h, w in histories.items() if all(h[t - 1][i] for i, t in event)))


# ------------------------------------------------- exact, no random numbers
@pytest.mark.parametrize(("red", "black", "added"), [
    ([1, 1], [1, 1], 1.0), ([3, 1], [2, 4], 2.0), ([2, 5], [7, 1], 0.5),
])
def test_two_node_consecutive_reds_match_remark_4_2(red: list[float], black: list[float], added: float) -> None:
    """Remark 4.2: P(Z_1,2 = 1, Z_1,1 = 1) and P(Z_1,3 = 1, Z_1,2 = 1) on the
    two-node complete network, in closed form."""
    h = _histories_with_engine_update(complete(2), red, black, added, added, 3)
    total = sum(red) + sum(black)
    want = analytic.polya_two_node_consecutive_probability(sum(red) / total, 2 * added / total)
    assert _prob(h, [(0, 1), (0, 2)]) == pytest.approx(want["steps 1 and 2"], rel=1e-12)
    assert _prob(h, [(0, 2), (0, 3)]) == pytest.approx(want["steps 2 and 3"], rel=1e-12)
    assert abs(want["steps 1 and 2"] - want["steps 2 and 3"]) > 1e-6  # the process is not stationary


@pytest.mark.parametrize(("n", "red", "black", "added"), [
    (3, [1, 2, 3], [3, 1, 2], 2.0), (4, [1, 1, 1, 5], [2, 2, 2, 2], 1.0),
])
def test_complete_network_marginals_match_lemmas_4_1_and_4_3(n: int, red: list[float], black: list[float],
                                                             added: float) -> None:
    """Lemma 4.1: P(Z_i,n = 1) = ρ for every node and step.  Lemma 4.3:
    P(Z_k,n = 1, Z_i,1 = 1) = ρ (ρ + (1 + (N-1)ρ) δ/N)/(1 + δ) for every n >= 2
    and every pair of nodes i, k (also i = k)."""
    steps = 3
    h = _histories_with_engine_update(complete(n), red, black, added, added, steps)
    assert sum(h.values()) == pytest.approx(1.0, rel=1e-12)
    rho = analytic.polya_complete_red_probability(red, black)
    pair = analytic.polya_complete_pair_probability(red, black, added)
    for i in range(n):
        for t in range(1, steps + 1):
            assert _prob(h, [(i, t)]) == pytest.approx(rho, rel=1e-12)
        for k in range(n):
            for t in range(2, steps + 1):
                assert _prob(h, [(i, 1), (k, t)]) == pytest.approx(pair, rel=1e-12)


def test_engine_update_equals_the_source_formulas_on_a_network_that_is_not_complete() -> None:
    """Every history of three steps on a path of three nodes with unequal urns
    and Δ_r ≠ Δ_b: the engine's update against Eqs. (1) and (3) in exact fractions."""
    red, black = [1, 2, 4], [3, 1, 2]
    mine = _histories_with_engine_update(path(3), [float(x) for x in red], [float(x) for x in black], 2.0, 3.0, 3)
    exact = _histories_from_eq_3([[1], [0, 2], [1]], red, black, 2, 3, 3)
    assert mine.keys() == exact.keys()
    for key, weight in exact.items():
        assert mine[key] == pytest.approx(float(weight), rel=1e-12)


def test_susceptibility_is_a_martingale_on_regular_networks_only() -> None:
    """Theorem 4.5: with equal urn sizes and Δ_r = Δ_b the mean share of red
    over the individual urns keeps its expected value from one step to the
    next on a regular network.  On a star it does not (Eq. 11 is not zero)."""
    def drift(g: StaticGraph, seed: int) -> float:
        """Largest |E[U-tilde_n | past] - U-tilde_{n-1}| along a random history."""
        rng = np.random.default_rng(seed)
        n = g.n_nodes
        adjacency = g.to_scipy()
        red = rng.integers(1, 6, n).astype(np.float64)
        total = np.full(n, 7.0)
        worst = 0.0
        for _ in range(6):
            chance = draw_probabilities(adjacency, red, total)
            # U_i after the step is linear in the node's own draw, so its expectation follows from the chance
            expected = float(np.mean((red + 2.0 * chance) / (total + 2.0)))
            worst = max(worst, abs(expected - float(np.mean(red / total))))
            add_draws(red, total, rng.random(n) < chance, 2.0, 2.0)
        return worst

    assert drift(ring(7), 1) < 1e-14 and drift(complete(5), 2) < 1e-14
    assert drift(star(6), 3) > 1e-3


# ------------------------------------------------------ the simulated draws
def _run(g: StaticGraph, params: dict[str, object], steps: int, runs: int, seed: int) -> NDArray[np.int8]:
    """All draws of ``runs`` independent runs: array (run, step, node)."""
    spec = models.get("PM-212")
    engine = engine_for(spec.engine, spec.rule)
    compiled = engine.compile(spec, g, spec.resolve_params(params))
    out = np.empty((runs, steps, g.n_nodes), np.int8)
    for r, s in enumerate(derive_seeds(seed, runs)):
        state = engine.initialise(compiled, InitSpec(), int(s))
        for t in range(steps):
            assert engine.advance(state, StopSpec(max_steps=t + 1)) == "step-limit"
            out[r, t] = state.codes
    return out


@pytest.mark.parametrize("memory", [0, 2])
def test_simulated_histories_have_the_exact_probabilities(memory: int) -> None:
    """Simulated runs on a path of three nodes over four steps against the
    exact probabilities (Eqs. 1 and 3; with memory 2, Proposition 3.3): for
    each node the 16 possible histories of its own draws, and the 8 joint
    outcomes of the three nodes at the last step, each by a chi-square test at
    the 0.1% level."""
    from scipy.stats import chi2

    red, black, steps, runs = [1, 2, 4], [3, 1, 2], 4, 20_000
    exact = _histories_from_eq_3([[1], [0, 2], [1]], red, black, 2, 3, steps, memory)
    draws = _run(path(3), {"red": red, "black": black, "add_red": 2, "add_black": 3, "memory": memory},
                 steps, runs, seed=11 + memory)
    for node in (0, 1, 2):
        cells = np.zeros(2 ** steps)
        for h, w in exact.items():
            cells[sum(h[t][node] << t for t in range(steps))] += float(w)
        seen = np.bincount((draws[:, :, node] << np.arange(steps)).sum(axis=1), minlength=2 ** steps)
        stat = float(((seen - runs * cells) ** 2 / (runs * cells)).sum())
        assert stat < chi2.ppf(0.999, 2 ** steps - 1), (node, stat)
    # the three nodes at the last step, jointly (8 cells): tests that the draws are simultaneous
    cells = np.zeros(8)
    for h, w in exact.items():
        cells[sum(h[-1][i] << i for i in range(3))] += float(w)
    seen = np.bincount((draws[:, -1, :] << np.arange(3)).sum(axis=1), minlength=8)
    assert float(((seen - runs * cells) ** 2 / (runs * cells)).sum()) < chi2.ppf(0.999, 7)


def test_memory_changes_the_process_only_after_it_runs_out() -> None:
    """With memory M the first M + 1 steps have the probabilities of the model
    without memory, and the next step does not (Proposition 3.3)."""
    red, black, nb = [1, 2, 4], [3, 1, 2], [[1], [0, 2], [1]]
    assert (_histories_from_eq_3(nb, red, black, 2, 3, 3, memory=2)
            == _histories_from_eq_3(nb, red, black, 2, 3, 3, memory=0))
    assert (_histories_from_eq_3(nb, red, black, 2, 3, 4, memory=2)
            != _histories_from_eq_3(nb, red, black, 2, 3, 4, memory=0))


def test_run_reports_what_the_urns_hold() -> None:
    """A whole run through the public interface: counts add up, the first row is
    the state before any draw, and the reported urn shares follow from the draws."""
    g = ring(12)
    r = simulate("PM-212", g, params={"red": 2, "black": 3}, max_steps=50, seed=4)
    assert r.stop_reason == "step-limit" and r.scalars["steps"] == 50
    assert np.all(r.series["healthy"] + r.series["infected"] == 12) and r.series["infected"][0] == 0
    assert r.series["mean share of red in own urn"][0] == pytest.approx(0.4)
    assert r.series["mean chance of a red draw"][0] == pytest.approx(0.4)
    share = r.node["share_of_red_draws"]
    # each urn: 2 red of 5 at the start, +2 red per red draw, +2 black per black draw
    assert np.allclose(r.node["red_share_own_urn"], (2 + 2 * 50 * share) / (5 + 2 * 50))
    assert r.scalars["share_infected_all_steps"] == pytest.approx(float(share.mean()))
