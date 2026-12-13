"""Verification of Push-Sum gossip (PM-294).

Source: Kempe, Dobra, Gehrke, 'Gossip-Based Computation of Aggregate
Information', FOCS 2003.  The source has no simulations, so the checks are a
round worked by hand, its exact statements (mass conservation, Proposition
2.2; the expected decay of the potential, by trying every choice of targets
and by simulation; flooding as powers of the share matrix, Sec. 2.3) and its
convergence claims.

Lemma 2.3 of the source prints the decay factor of the potential as
1/2 - 1/(2n).  Trying every choice of targets gives exactly 1/2 - 1/(4n)
(for n = 2 and the starting state: (1 + 0 + 1/4 + 1/4) / 4 = 3/8, by hand).
The tests assert the exact factor and the bound 1/2 that the source's
Theorem 2.1 uses; the printed constant is not asserted.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

import unde
import unde.analytic as an
from unde.engines import engine_for
from unde.engines.e3_pushsum import push_round
from unde.run.config import InitSpec, StopSpec
from unde.substrates.static import StaticGraph

MODEL = "PM-294"


def _kite() -> StaticGraph:
    """Five nodes with degrees 3, 2, 3, 1, 1: a triangle 0-1-2 with a tail 2-3 and a tail 0-4."""
    return StaticGraph.from_edges(5, [0, 0, 1, 2, 0], [1, 2, 2, 3, 4])


def _halves(state: np.ndarray, targets: list[int]) -> np.ndarray:
    """One round in which node i keeps half and sends half to ``targets[i]``."""
    n = len(targets)
    own = np.arange(n)
    return push_round(state, np.concatenate([own, own]), np.concatenate([own, np.asarray(targets)]),
                      np.full(2 * n, 0.5))


def _potential(v: np.ndarray) -> float:
    """sum_ij (v_ij - w_i / n)^2, written out."""
    n = v.shape[0]
    total = 0.0
    for i in range(n):
        w = sum(v[i])
        total += sum((v[i, j] - w / n) ** 2 for j in range(n))
    return float(total)


def test_one_round_by_hand() -> None:
    # sums 3, 6, 9 and weights 1; node 0 and node 1 send their half to node 1, node 2 to node 0
    pair = np.array([[3.0, 1.0], [6.0, 1.0], [9.0, 1.0]])
    after = _halves(pair, [1, 1, 0])
    assert np.array_equal(after, [[1.5 + 4.5, 1.0], [3.0 + 3.0 + 1.5, 1.5], [4.5, 0.5]])
    assert np.array_equal(after[:, 0] / after[:, 1], [6.0, 5.0, 9.0])
    # through the engine: two linked nodes that send to their only neighbour agree at once
    r = unde.simulate(MODEL, unde.graphs.path(2), {"mechanism": "neighbour"}, initial=[0.25, 1.0], seed=3)
    assert r.stop_reason == "absorbed" and r.scalars["rounds"] == 1
    assert np.array_equal(r.node["sum"], [0.625, 0.625]) and np.array_equal(r.node["weight"], [1.0, 1.0])
    assert np.array_equal(r.node["estimate"], [0.625, 0.625]) and r.scalars["average"] == 0.625


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_potential_factor_by_trying_every_choice_of_targets(n: int) -> None:
    """E[Phi_{t+1} | Phi_t] = (1/2 - 1/(4n)) Phi_t exactly, from the starting
    state and from a state with unequal weights; this is below the Phi_t / 2
    used in the proof of Theorem 2.1."""
    start = np.eye(n)
    mixed = _halves(_halves(start, [(i + 1) % n for i in range(n)]), [0] * n)
    assert not np.allclose(mixed.sum(axis=1), 1.0)   # everybody sent to node 0: unequal weights
    for v in (start, mixed):
        assert np.allclose(v.sum(axis=0), 1.0)       # mass conservation, Proposition 2.2
        before = _potential(v)
        assert abs(an.push_sum_potential(v) - before) < 1e-14
        after = [_potential(_halves(v, list(f))) for f in product(range(n), repeat=n)]
        assert all(np.allclose(_halves(v, list(f)).sum(axis=0), 1.0) for f in product(range(n), repeat=n))
        mean = float(np.mean(after))
        assert abs(mean - (0.5 - 0.25 / n) * before) < 1e-13
        assert mean <= 0.5 * before + 1e-15
    assert abs(_potential(start) - (n - 1)) < 1e-12   # rounding of 1/n
    assert an.push_sum_potential_factor(n) == 0.5 - 0.25 / n


@pytest.mark.parametrize("mechanism", ["uniform", "neighbour", "flooding"])
def test_sum_and_weight_are_conserved(mechanism: str) -> None:
    g = unde.graphs.barabasi_albert(200, 2, seed=5)
    start = np.random.default_rng(1).normal(3.0, 2.0, 200)
    for loss in (0.0, 0.3):
        r = unde.simulate(MODEL, g, {"mechanism": mechanism, "loss": loss}, initial=start, seed=7,
                          max_steps=30)
        assert r.stop_reason == "step-limit" and r.scalars["rounds"] == 30
        assert abs(r.node["sum"].sum() - start.sum()) < 1e-10
        assert abs(r.node["weight"].sum() - 200.0) < 1e-10
        assert abs(r.scalars["total_sum"] - start.sum()) < 1e-10
        assert abs(r.scalars["total_weight"] - 200.0) < 1e-10
        assert np.all(r.node["weight"] > 0.0)
        assert np.allclose(r.node["estimate"], r.node["sum"] / r.node["weight"])


def test_potential_of_simulated_runs_decays_by_the_exact_factor() -> None:
    """With one unit placed on node 0 the sum of node i is its contribution
    v_i0; by the symmetry of uniform gossip E sum_i (v_i0 - w_i / n)^2 is
    Phi / n, that is (1 - 1/n) (1/2 - 1/(4n))^t after t rounds.  The factor
    1/2 - 1/(2n) printed in Lemma 2.3 would give a value 24% lower here."""
    n, rounds, runs = 8, 4, 4000
    spec = unde.models.get(MODEL)
    engine = engine_for("E3", spec.rule)
    compiled = engine.compile(spec, unde.graphs.complete(n), spec.resolve_params({}))
    values = np.empty(runs)
    for seed in range(runs):
        state = engine.initialise(compiled, InitSpec(mode="nodes", nodes=[0]), seed)
        assert engine.advance(state, StopSpec(max_steps=rounds)) == "step-limit"
        node = engine.node(state)
        values[seed] = float(((node["sum"] - node["weight"] / n) ** 2).sum())
    expected = (1 - 1 / n) * (0.5 - 0.25 / n) ** rounds
    error = values.std(ddof=1) / np.sqrt(runs)
    assert abs(values.mean() - expected) < 4 * error
    printed = (1 - 1 / n) * (0.5 - 0.5 / n) ** rounds     # with the constant of Lemma 2.3 as printed
    assert abs(values.mean() - printed) > 6 * error
    assert error < 0.03 * expected            # the comparison is sharp enough to mean something


def test_flooding_follows_the_powers_of_the_share_matrix() -> None:
    g = _kite()
    degree = [3, 2, 3, 1, 1]
    links = [(0, 1), (0, 2), (1, 2), (2, 3), (0, 4)]
    share = np.zeros((5, 5))
    for i in range(5):
        share[i, i] = 1 / (degree[i] + 1)
    for a, b in links:
        share[a, b] = 1 / (degree[a] + 1)
        share[b, a] = 1 / (degree[b] + 1)
    assert np.allclose(share.sum(axis=1), 1.0)
    start = np.array([2.0, -1.0, 0.5, 4.0, 3.0])
    rounds = 7
    r = unde.simulate(MODEL, g, {"mechanism": "flooding"}, initial=start, seed=1, max_steps=rounds)
    power = np.linalg.matrix_power(share, rounds)
    assert np.allclose(r.node["sum"], start @ power, atol=1e-13)
    assert np.allclose(r.node["weight"], np.ones(5) @ power, atol=1e-13)
    assert np.allclose(an.push_sum_flooding_contributions(g, rounds), power.T, atol=1e-13)
    # run to the end: the weights settle at n x the stationary distribution, (d + 1) / sum (d + 1)
    end = unde.simulate(MODEL, g, {"mechanism": "flooding"}, initial=start, seed=1)
    assert end.stop_reason == "absorbed"
    assert np.allclose(end.node["weight"], 5 * (np.array(degree) + 1) / (sum(degree) + 5), atol=1e-9)
    assert np.allclose(end.node["estimate"], start.mean(), atol=1e-11)
    # flooding has no randomness: another seed gives the same run
    again = unde.simulate(MODEL, g, {"mechanism": "flooding"}, initial=start, seed=99)
    assert np.array_equal(again.node["sum"], end.node["sum"])


@pytest.mark.parametrize("mechanism", ["uniform", "neighbour", "flooding"])
def test_estimates_converge_to_the_average(mechanism: str) -> None:
    g = unde.graphs.random_regular(100, 4, seed=2)
    start = np.random.default_rng(3).uniform(1.0, 5.0, 100)
    r = unde.simulate(MODEL, g, {"mechanism": mechanism}, initial=start, seed=11)
    assert r.stop_reason == "absorbed" and r.scalars["agreed"] == 1
    assert np.allclose(r.node["estimate"], start.mean(), rtol=1e-10)
    assert r.scalars["largest_relative_error"] < 1e-10
    error = r.series["largest relative error of an estimate"]
    assert error[0] > 0.1 and error[-1] < 1e-10
    if mechanism == "uniform":
        # Theorem 2.1: O(log n + log 1/eps) rounds; the potential halves per round on average
        assert r.scalars["rounds"] < 150


def _rounds_to(error: np.ndarray, level: float) -> int:
    return int(np.argmax(error <= level))


def test_message_loss_slows_uniform_gossip_within_theorem_2_4() -> None:
    """Theorem 2.4: with loss mu the number of rounds is at most 2 / (1 - mu)^2
    times the number without loss."""
    g = unde.graphs.complete(64)
    start = np.random.default_rng(5).uniform(1.0, 2.0, 64)
    rounds = {}
    for loss in (0.0, 0.5):
        needed = []
        for seed in range(40):
            r = unde.simulate(MODEL, g, {"loss": loss}, initial=start, seed=seed)
            assert r.stop_reason == "absorbed"
            assert abs(r.scalars["total_weight"] - 64.0) < 1e-10
            needed.append(_rounds_to(r.series["largest relative error of an estimate"], 1e-6))
        rounds[loss] = float(np.mean(needed))
    assert rounds[0.0] < rounds[0.5] <= 2 / (1 - 0.5) ** 2 * rounds[0.0]


def test_starting_conditions_and_refusals() -> None:
    g = unde.graphs.random_regular(30, 3, seed=1)
    marked = unde.simulate(MODEL, g, initial=[0, 4, 9], seed=2)
    assert abs(marked.scalars["average"] - 3 / 30) < 1e-15
    assert np.array_equal(np.flatnonzero(marked.node["initial_value"]), [0, 4, 9])
    drawn = unde.simulate(MODEL, g, initial=InitSpec(mode="random-values"), seed=2)
    assert 0.0 <= drawn.node["initial_value"].min() and drawn.node["initial_value"].max() <= 1.0
    same = unde.simulate(MODEL, g, initial=InitSpec(mode="random-values"), seed=2)
    assert np.array_equal(drawn.node["estimate"], same.node["estimate"])
    # a node without links has nobody to send to under 'neighbour'
    lonely = StaticGraph.from_edges(3, [0], [1])
    with pytest.raises(ValueError, match="no links"):
        unde.simulate(MODEL, lonely, {"mechanism": "neighbour"}, seed=1)
    with pytest.raises(ValueError, match="below 1"):
        unde.simulate(MODEL, g, {"loss": 1.0}, seed=1)
    with pytest.raises(ValueError, match="undirected"):
        unde.simulate(MODEL, StaticGraph.from_edges(3, [0, 1, 2], [1, 2, 0], directed=True), seed=1)
    # two separate pairs under flooding: each pair reaches its own average
    apart = StaticGraph.from_edges(4, [0, 2], [1, 3])
    r = unde.simulate(MODEL, apart, {"mechanism": "flooding"}, initial=[1.0, 3.0, 10.0, 20.0], seed=1,
                      max_steps=200)
    assert r.stop_reason == "step-limit"
    assert np.allclose(r.node["estimate"], [2.0, 2.0, 15.0, 15.0])
