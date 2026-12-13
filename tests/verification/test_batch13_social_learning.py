"""Verification of non-Bayesian social learning (PM-234).

Source: Jadbabaie, Sandroni, Tahbaz-Salehi, 'Non-Bayesian Social Learning'
(PIER Working Paper 10-005, February 2010; Games and Economic Behavior 76,
210 (2012)).  Checks: whole runs against the update of Eq. 3 applied by hand
to the signals the run drew; the two special cases the source names (repeated
averaging without informative signals, Bayes' rule for agents that listen to
nobody); the signal frequencies; Theorem 3 on the source's Example 2; and the
failure of learning in its Example 1.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy import stats

import unde
import unde.analytic as an
from unde.substrates.static import StaticGraph


def _weights(graph: StaticGraph, self_reliance: Any) -> np.ndarray:
    """The matrix A: a_ii on the diagonal, the rest of each row shared among
    the nodes the row's agent listens to in proportion to the link weights."""
    w = graph.to_scipy().toarray()
    n = w.shape[0]
    own = np.broadcast_to(np.asarray(self_reliance, float), (n,)).copy()
    a = np.zeros((n, n))
    for i in range(n):
        if w[i].sum() == 0.0:
            own[i] = 1.0
        else:
            a[i] = (1.0 - own[i]) * w[i] / w[i].sum()
        a[i, i] = own[i]
    return a


def _first_signal_chance(n: int, k: int, marked: Any, other: Any) -> np.ndarray:
    """chance[i, s]: probability that agent i sees the first signal in state s."""
    pm = np.broadcast_to(np.asarray(marked, float), (n,))
    po = np.broadcast_to(np.asarray(other, float), (n,))
    chance = np.repeat(po[:, None], k, axis=1)
    chance[np.arange(n), 1 + np.arange(n) % (k - 1)] = pm
    return chance


def _beliefs(r: Any, k: int) -> np.ndarray:
    return np.column_stack([r.node[f"belief_{s}"] for s in range(k)])


RING = StaticGraph.from_edges(6, range(6), [(i + 1) % 6 for i in range(6)])
_RNG = np.random.default_rng(3)
_W = np.where(_RNG.random((7, 7)) < 0.4, _RNG.uniform(0.5, 2.0, (7, 7)), 0.0)
_W[4] = 0.0  # agent 4 listens to nobody
DIRECTED = StaticGraph.from_scipy(_W, directed=True, weighted=True)
RUNS = {
    "ring-uniform": (RING, {"n_states": 4, "truth": 2, "start": "uniform", "self_reliance": 0.3,
                            "signal_marked": 0.8, "signal_other": 0.35}, None),
    "directed-weighted-seeded": (DIRECTED, {"n_states": 5, "truth": 0, "start": "seeded",
                                            "self_reliance": [0.2, 0.9, 0.5, 0.0, 0.4, 1.0, 0.6],
                                            "signal_marked": [0.5, 0.6, 0.7, 0.8, 0.9, 0.3, 0.2],
                                            "signal_other": [0.25, 0.3, 0.2, 0.1, 0.5, 0.6, 0.2]}, [1, 5]),
}


@pytest.mark.parametrize("case", list(RUNS))
def test_beliefs_follow_eq_3_along_a_run(case: str) -> None:
    """A run is repeated with step limits 0, 1, 2, ...; the signals each agent
    saw in a period are read off the growth of its count of first signals, and
    Eq. 3 is applied to them with a dense matrix A built here.  The beliefs
    must agree at every period, for every agent and state."""
    graph, params, seeds = RUNS[case]
    n, k, truth = graph.n_nodes, int(params["n_states"]), int(params["truth"])
    a = _weights(graph, params["self_reliance"])
    assert np.allclose(a.sum(axis=1), 1.0)
    chance = _first_signal_chance(n, k, params["signal_marked"], params["signal_other"])
    start = unde.simulate("PM-234", graph, params, initial=seeds, seed=8, max_steps=1)
    mu = np.column_stack([start.node[f"initial_belief_{s}"] for s in range(k)])
    if seeds is None:
        assert np.allclose(mu, 1.0 / k)
    else:
        closed = np.setdiff1d(np.arange(n), seeds)
        assert np.allclose(mu[seeds], 1.0 / k) and np.all(mu[closed, truth] == 0.0)
        assert np.allclose(np.delete(mu[closed], truth, axis=1), 1.0 / (k - 1))
    seen = np.zeros(n, int)
    for t in range(1, 41):
        r = unde.simulate("PM-234", graph, params, initial=seeds, seed=8, max_steps=t)
        first = r.node["first_signals_seen"] - seen
        assert set(first.tolist()) <= {0, 1}
        seen = r.node["first_signals_seen"]
        like = np.where(first[:, None] == 1, chance, 1.0 - chance)
        mu = an.social_learning_update(mu, a, like)
        assert np.allclose(_beliefs(r, k), mu, rtol=1e-11, atol=1e-15)
        assert np.allclose(mu.sum(axis=1), 1.0)
        assert abs(r.series["mean belief in the true state"][-1] - mu[:, truth].mean()) < 1e-12
        assert np.array_equal(r.node["final_state"], np.argmax(_beliefs(r, k), axis=1))
    assert seen.sum() not in (0, 40 * n)  # both signals occurred


def test_without_information_beliefs_follow_repeated_averaging() -> None:
    """Sec. 3.3: when signals carry no information the update 'reduces to the
    belief update model of DeGroot': mu(t) = A^t mu(0), whatever the signals."""
    params = {"n_states": 3, "start": "seeded", "self_reliance": 0.25, "signal_marked": 0.4,
              "signal_other": 0.4}
    a = _weights(DIRECTED, 0.25)
    first = unde.simulate("PM-234", DIRECTED, params, initial=[0, 3], seed=1, max_steps=1)
    start = np.column_stack([first.node[f"initial_belief_{s}"] for s in range(3)])
    assert np.all(start[[0, 3]] == 1 / 3) and np.all(start[[1, 2, 4, 5, 6]] == [0.0, 0.5, 0.5])
    for t in (1, 2, 7, 30):
        for seed in (1, 2):
            r = unde.simulate("PM-234", DIRECTED, params, initial=[0, 3], seed=seed, max_steps=t)
            assert np.allclose(_beliefs(r, 3), an.social_learning_without_signals(start, a, t), atol=1e-13)
            assert np.allclose(_beliefs(r, 3), np.linalg.matrix_power(a, t) @ start, atol=1e-13)


def test_agents_that_listen_to_nobody_are_bayesian() -> None:
    """Sec. 3.3: with A the identity 'our model reduces to the standard
    Bayesian case'.  Each agent's belief must be its prior times the
    likelihood of the signals it saw, normalised (the closed form for
    independent signals)."""
    n, k, truth, t = 9, 4, 1, 60
    g = unde.graphs.ring(n)
    marked, other = 0.7, 0.45
    params = {"n_states": k, "truth": truth, "start": "uniform", "self_reliance": 1.0,
              "signal_marked": marked, "signal_other": other}
    r = unde.simulate("PM-234", g, params, seed=4, max_steps=t)
    chance = _first_signal_chance(n, k, marked, other)
    mu = _beliefs(r, k)
    for i in range(n):
        h = int(r.node["first_signals_seen"][i])
        expected = an.bayes_two_signal_posterior(np.full(k, 1 / k), chance[i], h, t)
        assert np.allclose(mu[i], expected, rtol=1e-9)
        by_hand = chance[i] ** h * (1 - chance[i]) ** (t - h)
        assert np.allclose(mu[i], by_hand / by_hand.sum(), rtol=1e-9)
        # an agent cannot tell the states it does not mark from one another
        rest = [s for s in range(k) if s != 1 + i % (k - 1)]
        assert np.allclose(mu[i, rest], mu[i, rest[0]], rtol=1e-9)
    # a network without links gives the same rule: everybody relies on itself whatever the parameter
    alone = unde.simulate("PM-234", StaticGraph.from_edges(n, [], []), {**params, "self_reliance": 0.2},
                          seed=4, max_steps=t)
    assert np.array_equal(_beliefs(alone, k), mu)


def test_signals_are_drawn_at_the_true_state() -> None:
    """Sec. 3.3: the signal profile 'is realized according to the probability
    law l(. | theta*)'.  The count of first signals of the agents that mark
    the true state, and of the others, is tested against its binomial
    distribution (two-sided, 0.1% level each; fixed seed)."""
    n, k, truth, t = 300, 4, 2, 200
    g = unde.graphs.ring(n)
    marked, other = 0.62, 0.31
    r = unde.simulate("PM-234", g, {"n_states": k, "truth": truth, "start": "uniform",
                                    "signal_marked": marked, "signal_other": other}, seed=6, max_steps=t)
    mark = 1 + np.arange(n) % (k - 1)
    seen = r.node["first_signals_seen"]
    for group, p in ((mark == truth, marked), (mark != truth, other)):
        trials = int(group.sum()) * t
        assert stats.binomtest(int(seen[group].sum()), trials, p).pvalue > 1e-3
    assert r.scalars["first_signals"] == int(seen.sum())
    # independence across agents and periods: the per-agent counts have the binomial variance
    z = (seen[mark != truth] - t * other) / np.sqrt(t * other * (1 - other))
    assert abs(z.var() - 1.0) < 4.0 * np.sqrt(2.0 / z.size)


def _example_2() -> tuple[StaticGraph, dict[str, Any]]:
    """Seven agents on a directed cycle, agent i hearing agent i + 1 (agent 7
    hears agent 1); eight states; l_i(H | theta) = i / (i + 1) if theta is
    theta_i and 1 / (i + 1)^2 otherwise."""
    i = np.arange(1, 8)
    g = StaticGraph.from_edges(7, range(7), [(j + 1) % 7 for j in range(7)], directed=True)
    return g, {"n_states": 8, "truth": 0, "signal_marked": (i / (i + 1)).tolist(),
               "signal_other": (1 / (i + 1) ** 2).tolist()}


def test_example_2_everybody_learns_the_true_state() -> None:
    """Theorem 3 on Example 2: 'all agents will asymptotically learn the true
    underlying state', although every agent alone can rule out one state
    only; and if agents ignore their neighbours 'they have no means of
    learning'.  Also with a single agent that considers the truth possible
    (condition (c)), and Proposition 2 (beliefs become equal)."""
    g, params = _example_2()
    for start, seeds in (("uniform", None), ("seeded", [3])):
        for seed in range(3):
            r = unde.simulate("PM-234", g, {**params, "start": start, "self_reliance": 0.5},
                              initial=seeds, seed=seed, max_steps=30_000)
            # the result is a limit: the lowest belief in the truth must keep approaching 1
            # (measured over ten runs: 1 - belief between 1e-12 and 8e-6 after 30,000 periods)
            short = 1.0 - r.series["lowest belief in the true state"][[300, 1000, 3000, 10_000, 30_000]]
            assert np.all(np.diff(short) < 0.0) and short[-1] < 1e-4
            assert r.scalars["largest_disagreement"] < 1e-4 and r.scalars["all_favour_truth"] == 1
            if seeds is not None:
                assert r.series["mean belief in the true state"][0] == pytest.approx(1 / 8 / 7)
    # alone: each agent rules out its own state and stays undecided among the other seven
    alone = unde.simulate("PM-234", g, {**params, "start": "uniform", "self_reliance": 1.0}, seed=0,
                          max_steps=3000)
    beliefs = _beliefs(alone, 8)
    for i in range(7):
        rest = [s for s in range(8) if s != i + 1]
        assert beliefs[i, i + 1] < 1e-6 and np.allclose(beliefs[i, rest], 1 / 7, atol=1e-6)


def test_example_1_one_sided_listening_prevents_learning() -> None:
    """Example 1: agent 1 has informative signals and gives weight alpha to
    agent 2, whose signals carry no information and who listens to nobody.
    Agent 2's belief never moves, and agent 1's belief in the false state
    'cannot converge to zero': by its law of motion it stays at or above
    alpha times agent 2's belief.  With the link reversed into a two-way one
    (a strongly connected network) both learn."""
    alpha = 0.3
    one_way = StaticGraph.from_edges(2, [0], [1], directed=True)
    params = {"n_states": 2, "truth": 0, "start": "uniform", "self_reliance": 1 - alpha,
              "signal_marked": [0.05, 0.5], "signal_other": [0.95, 0.5]}
    for seed in range(5):
        r = unde.simulate("PM-234", one_way, params, seed=seed, max_steps=2000)
        assert r.node["belief_1"][1] == 0.5 and r.node["belief_0"][1] == 0.5
        assert r.node["belief_1"][0] >= alpha * 0.5 - 1e-12
        assert r.series["lowest belief in the true state"][1:].max() <= 1 - alpha * 0.5 + 1e-12
        assert r.stop_reason == "step-limit"
    both = unde.simulate("PM-234", unde.graphs.path(2), params, seed=0, max_steps=2000)
    assert both.scalars["lowest_belief_in_truth"] > 1 - 1e-9
