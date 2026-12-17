"""Verification of PM-272 Learning from neighbours (neighbour-learning rule of
engine E1).

Source: Bala and Goyal, 'Learning from Neighbors' (July 1996 manuscript of
Review of Economic Studies 65, 595 (1998)).  The decision problem is their
Example 2.1: a new action that pays 1 with probability theta (good) or
1 - theta (bad) against a known action; an agent takes the new action when
its belief that it is good is at least 1/2 (Eq. 2.4) and updates the belief
by Bayes' rule over the outcomes of its own trial and of the trials of the
agents it observes (Eq. 2.10).

The checks compare the engine with (a) the gambler's-ruin probability for an
agent on its own, (b) the exact distribution of the common count of a group
in which everybody observes everybody, (c) beliefs recomputed here from the
recorded outcomes by multiplying likelihoods, (d) the source's Example 4.1
(a Royal Family whose bad first results turn everybody away) and (e) the
long-run agreement of a connected society (Theorem 3.2).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import unde
from unde import analytic
from unde.engines import engine_for
from unde.engines.rng import derive_seeds
from unde.run.config import InitSpec, StopSpec
from unde.substrates import complete, random_regular
from unde.substrates.static import StaticGraph

SPEC = unde.models.get("PM-272")
ENGINE: Any = engine_for("E1", SPEC.rule)


def _compiled(g: StaticGraph, **params: Any) -> Any:
    return ENGINE.compile(SPEC, g, SPEC.resolve_params(params))


def _alone() -> StaticGraph:
    return StaticGraph.from_edges(1, [], [])


def _within(observed: float, exact: float, runs: int, sigmas: float = 4.5) -> bool:
    return abs(observed - exact) < sigmas * math.sqrt(exact * (1 - exact) / runs)


def test_single_agent_gives_up_with_the_gamblers_ruin_probability() -> None:
    """An agent that observes nobody and starts with belief 0.6 at theta = 0.7
    gives up when failures exceed successes by 1 (0.6/0.4 x (3/7) < 1): the
    count is a random walk with up-probability 0.7 that is stopped at -1.
    Ever reaching -1 has probability (1 - theta)/theta = 3/7 (the source's
    footnote 24 and the remark after Lemma 4.1 rest on this walk)."""
    theta, prior = 0.7, 0.6
    assert analytic.learning_observations_needed(prior, theta) == 0
    assert abs(analytic.learning_ruin_probability(prior, theta) - 3 / 7) < 1e-12
    # a more confident agent needs three net failures: (3/7)^3
    assert analytic.learning_observations_needed(0.9, theta) == -2
    assert abs(analytic.learning_ruin_probability(0.9, theta) - (3 / 7) ** 3) < 1e-12
    compiled = _compiled(_alone(), success=theta, prior_seeded=prior)
    runs = 6000
    for periods in (1, 3, 60):
        # by hand: gone after 1 period: 0.3; after 3: 0.3 + 0.7 * 0.3 * 0.3 (up, down, down)
        exact = analytic.learning_abandon_probability(prior, theta, 1, periods)
        if periods == 1:
            assert abs(exact - 0.3) < 1e-12
        if periods == 3:
            assert abs(exact - (0.3 + 0.7 * 0.3 * 0.3)) < 1e-12
        gone = 0
        for s in derive_seeds(periods, runs):
            state = ENGINE.initialise(compiled, InitSpec(), int(s))
            why = ENGINE.advance(state, StopSpec(max_steps=periods))
            out = ENGINE.scalars(state)
            assert (why == "absorbed") == bool(out["all_known_action"])
            gone += out["all_known_action"]
        assert _within(gone / runs, exact, runs)
    # the exact finite-time values rise to the limit 3/7: short by 2.7e-5 after 60 periods and by
    # less than 1e-10 after 200
    assert 0 < 3 / 7 - analytic.learning_abandon_probability(prior, theta, 1, 60) < 1e-4
    assert abs(analytic.learning_abandon_probability(prior, theta, 1, 200) - 3 / 7) < 1e-10


@pytest.mark.parametrize("truth", ["better", "worse"])
def test_group_that_sees_everything_follows_the_exact_count_distribution(truth: str) -> None:
    """Five agents who all observe each other, with one starting belief, see
    the same outcomes and act alike; the common count moves by 2 X - 5 per
    period, X binomial(5, q).  The probability of having given up by a given
    period is computed here by following the count's distribution."""
    theta, prior, group = 0.6, 0.7, 5
    q = theta if truth == "better" else 1 - theta
    need = analytic.learning_observations_needed(prior, theta)
    assert need == -2  # 0.7/0.3 x (2/3)^2 > 1 > 0.7/0.3 x (2/3)^3: gives up at -3
    compiled = _compiled(complete(group), success=theta, truth=truth, prior_seeded=prior, prior_others=prior)
    runs = 5000
    for periods in (1, 4, 25):
        # independent of the package's function: a vector over counts
        offset = 5 * periods + 3
        alive = np.zeros(2 * offset + 1)
        alive[offset] = 1.0
        gone = 0.0
        jump = [math.comb(group, x) * q ** x * (1 - q) ** (group - x) for x in range(group + 1)]
        for _ in range(periods):
            nxt = np.zeros_like(alive)
            for c in np.flatnonzero(alive):
                for x in range(group + 1):
                    new = c - offset + 2 * x - group
                    if new < need:
                        gone += alive[c] * jump[x]
                    else:
                        nxt[new + offset] += alive[c] * jump[x]
            alive = nxt
        assert abs(gone - analytic.learning_abandon_probability(prior, theta, group, periods, truth)) < 1e-12
        count = 0
        for s in derive_seeds(100 + periods, runs):
            state = ENGINE.initialise(compiled, InitSpec(), int(s))
            ENGINE.advance(state, StopSpec(max_steps=periods))
            out = ENGINE.scalars(state)
            assert out["same_action"] == 1  # they always act alike
            count += out["all_known_action"]
        assert _within(count / runs, gone, runs)
    if truth == "worse":
        # a bad new action is given up almost surely: after 25 periods only a small share still tries
        assert gone > 0.97


def _mixed_graph() -> StaticGraph:
    """Seven agents with one-sided observation: links i -> j mean i observes j."""
    arcs = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3), (6, 0), (6, 3), (0, 6), (4, 0)]
    return StaticGraph.from_edges(7, [a for a, _ in arcs], [b for _, b in arcs], directed=True)


def test_beliefs_are_bayes_rule_over_the_observed_outcomes() -> None:
    """Eq. 2.10: posterior proportional to prior x product over the observed
    agents (the agent itself included) of the likelihood of their outcomes.
    Recomputed period by period from the outcomes the run reports, with the
    two likelihoods theta and 1 - theta written out; actions follow Eq. 2.4."""
    theta = 0.62
    g = _mixed_graph()
    sees = [[i, *(int(v) for v in g.indices[g.indptr[i]:g.indptr[i + 1]])] for i in range(7)]
    prior = np.array([0.8, 0.45, 0.55, 0.3, 0.6, 0.52, 0.2])
    for truth, seed in (("better", 1), ("worse", 2), ("better", 3)):
        compiled = _compiled(g, success=theta, truth=truth)
        state = ENGINE.initialise(compiled, InitSpec(mode="values", values=[float(x) for x in prior]), seed)
        good, bad = prior.copy(), 1.0 - prior  # unnormalised weights of the two states
        assert np.array_equal(state.codes, prior >= 0.5)
        for period in range(1, 41):
            acted = state.codes.copy()
            why = ENGINE.advance(state, StopSpec(max_steps=period))
            if not acted.any():
                assert why == "absorbed"
                break
            outcome = ENGINE.node(state)["last_outcome"]
            assert np.array_equal(outcome != 0, acted == 1)  # exactly the agents on the new action tried it
            for i in range(7):
                for j in sees[i]:
                    if outcome[j] == 1:
                        good[i] *= theta
                        bad[i] *= 1 - theta
                    elif outcome[j] == -1:
                        good[i] *= 1 - theta
                        bad[i] *= theta
            belief = good / (good + bad)
            assert np.allclose(ENGINE.node(state)["belief"], belief, rtol=1e-9, atol=1e-12)
            assert np.all(np.abs(belief - 0.5) > 1e-6)  # no ties in this example
            assert np.array_equal(state.codes, belief >= 0.5)
        assert period > 5


def _royal_society(n: int) -> StaticGraph:
    """Example 4.1 on a ring: agent i observes i - 1 and i + 1 and the Royal
    Family, agents 0 to 4."""
    src, dst = [], []
    for i in range(n):
        for j in {(i - 1) % n, (i + 1) % n, 0, 1, 2, 3, 4} - {i}:
            src.append(i)
            dst.append(j)
    return StaticGraph.from_edges(n, src, dst, directed=True)


def test_royal_family_overwhelms_local_information_as_in_example_4_1() -> None:
    """Example 4.1: everybody starts on the new action with a belief above
    1/2 and below 1/(1 + p^2), p = (1 - theta)/theta, and observes the two
    agents next to it and a Royal Family of five.  Whenever all five royal
    trials of period 1 fail, every agent takes the known action from period 2
    on: the five failures outweigh the at most three local successes.  With
    beliefs just above 1/(1 + p^2) the conclusion fails for exactly the
    agents whose three local trials all succeeded."""
    theta, n = 0.55, 30
    p = (1 - theta) / theta
    bound = 1 / (1 + p * p)
    assert 0.59 < bound < 0.6
    g = _royal_society(n)
    # agents observed besides oneself: royals see the other four (and one commoner at the ends of
    # the family), commoners see the five royals and their non-royal neighbours
    observed = [5, 4, 4, 4, 5, 6, *[7] * (n - 7), 6]
    assert [int(g.indptr[i + 1] - g.indptr[i]) for i in range(n)] == observed
    royal = np.arange(5)
    local = [sorted({(i - 1) % n, i, (i + 1) % n} - set(royal.tolist())) for i in range(n)]
    for prior, inside in ((0.51, True), (0.598, True), (0.601, False)):
        # truth 'worse' only makes royal failures more frequent; the argument does not depend on it
        compiled = _compiled(g, success=theta, truth="worse", prior_seeded=prior, prior_others=prior)
        events = exceptions = 0
        for s in derive_seeds(7, 1500):
            state = ENGINE.initialise(compiled, InitSpec(), int(s))
            assert state.codes.all()
            why = ENGINE.advance(state, StopSpec(max_steps=1))
            outcome = ENGINE.node(state)["last_outcome"]
            if not np.all(outcome[royal] == -1):
                continue
            events += 1
            lucky = np.array([len(local[i]) == 3 and all(outcome[j] == 1 for j in local[i]) for i in range(n)])
            if inside:
                assert why == "absorbed" and not state.codes.any()
                assert ENGINE.scalars(state)["abandoned_period"] == 2
            else:
                assert np.array_equal(state.codes == 1, lucky)
                exceptions += int(lucky.any())
        # all five royals fail with probability 0.55^5 = 0.05: about 75 of 1500 runs
        assert events > 40
        if not inside:
            assert exceptions > 5
    # the probability the source gives for the event when the new action is the better one
    assert abs((1 - theta) ** 5 - 0.45 ** 5) < 1e-15


def test_connected_society_ends_on_one_action() -> None:
    """Theorem 3.2: in a connected society all agents obtain the same utility
    in the long run.  In Example 2.1 the two actions pay differently (theta
    against 1/2), so in the end all agents take the same action: all the
    known one (the run is absorbed) or all the new one.  A limit statement;
    checked at 3000 periods on a connected random network of 60 agents with
    mixed starting beliefs, where every one of 200 runs had reached agreement
    when the test was written.  With the worse new action every run must end
    on the known action."""
    g = random_regular(60, 3, seed=5)
    rng = np.random.default_rng(12)
    prior = [float(x) for x in rng.uniform(0.3, 0.7, 60)]
    init = InitSpec(mode="values", values=prior)
    outcomes: dict[str, NDArray[np.int64]] = {}
    for truth in ("better", "worse"):
        compiled = _compiled(g, success=0.6, truth=truth)
        ends = []
        for s in derive_seeds(31, 200):
            state = ENGINE.initialise(compiled, init, int(s))
            why = ENGINE.advance(state, StopSpec(max_steps=3000))
            out = ENGINE.scalars(state)
            assert out["same_action"] == 1
            assert (why == "absorbed") == bool(out["all_known_action"])
            if out["all_new_action"]:
                # beliefs of agents on the good action go to certainty
                assert truth == "better" and out["mean_belief"] > 0.999
            ends.append(out["all_new_action"])
        outcomes[truth] = np.asarray(ends)
    assert outcomes["worse"].sum() == 0
    assert outcomes["better"].mean() > 0.9  # about 30 early adopters: giving up a good action is rare
