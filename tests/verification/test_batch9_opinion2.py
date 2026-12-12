"""Verification of three opinion models.

PM-313 attraction-repulsion (Axelrod, Daymude, Forrest 2021), PM-314
weighted-median opinion dynamics (Mei, Bullo, Chen, Hendrickx, Dörfler 2022)
and PM-236 argument exchange (Mäs, Flache 2013).  Each model is checked
against worked examples and formulas of its source, against an exact
calculation on a small case done here by other means, and against a result of
the source's simulations.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

import unde
from unde import analytic
from unde.engines import engine_for
from unde.engines.e1_opinion import (
    _ar_turns,
    attract_or_repel,
    interaction_probability,
    weighted_median,
)
from unde.engines.e12_argument import (
    _events,
    at_equilibrium,
    bipolarization,
    hear,
    partner_probabilities,
    similarity,
)
from unde.engines.rng import randint, seed_state, uniform
from unde.run.config import InitSpec
from unde.substrates import complete, erdos_renyi, watts_strogatz
from unde.substrates.static import StaticGraph


# ===================================================== PM-313 attraction-repulsion
def test_arm_worked_example_of_the_source() -> None:
    """The source's example of the Attraction-Repulsion Rule: an actor at 0.4
    with T = 0.15 and R = 0.25 moves to 0.425 after meeting 0.5 and to 0.475
    after meeting 0.1; and of the Interaction Rule: 50% at distance E, 25% at
    2E, 1/sqrt(2) = 71% at E/2."""
    assert attract_or_repel(0.4, 0.5, 0.15, 0.25) == pytest.approx(0.425, abs=1e-15)
    assert attract_or_repel(0.4, 0.1, 0.15, 0.25) == pytest.approx(0.475, abs=1e-15)
    assert attract_or_repel(0.25, 0.5, 0.25, 0.25) == 0.3125  # a distance of exactly T attracts
    assert attract_or_repel(0.9, 0.1, 0.15, 0.25) == 1.0  # repelled past the end: kept at 1
    assert attract_or_repel(0.05, 0.8, 0.15, 0.25) == 0.0
    for e in (0.1, 0.37):
        assert interaction_probability(e, e) == pytest.approx(0.5)
        assert interaction_probability(2 * e, e) == pytest.approx(0.25)
        assert interaction_probability(e / 2, e) == pytest.approx(1 / math.sqrt(2))
        assert analytic.attraction_repulsion_interaction_probability(e, e) == pytest.approx(0.5)
    # through the model: two agents that always interact (huge exposure); after one step (two
    # turns: first-first, second-second, first-second, second-first) the positions are one of
    # the four outcomes worked out by hand
    a, b = 0.4, 0.5
    a1, b1 = a + 0.25 * (b - a), b + 0.25 * (a - b)
    by_hand = {(a1 + 0.25 * (b - a1), b), (a, b1 + 0.25 * (a - b1)),
               (a1, b + 0.25 * (a1 - b)), (a + 0.25 * (b1 - a), b1)}
    seen = set()
    for seed in range(40):
        r = unde.simulate("PM-313", params={"agents": 2, "exposure": 1e12, "tolerance": 0.15},
                          initial=[a, b], seed=seed, max_steps=1)
        got = tuple(r.node["final_opinion"])
        assert any(got == pytest.approx(h, abs=1e-15) for h in by_hand)
        seen.add(tuple(round(v, 12) for v in got))
    assert len(seen) == len(by_hand)
    assert analytic.attraction_repulsion_polarization_of_split(0.3) == pytest.approx(0.21)


@pytest.mark.parametrize("self_interest", [0.0, 0.3])
def test_arm_one_turn_matches_exact_expectation(self_interest: float) -> None:
    """Mean position of every agent after one turn, over many seeds, against
    the exact expectation summed over who is picked and whom it meets."""
    x = np.array([0.02, 0.2, 0.33, 0.5, 0.58, 0.97])
    x0 = np.array([0.5, 0.1, 0.9, 0.5, 0.2, 0.6])
    tol, resp, expo = 0.2, 0.4, 0.15
    n = x.size
    mean = np.zeros(n)
    second = np.zeros(n)
    for i in range(n):  # exact first and second moments of agent i's position after one turn
        outcomes = [(self_interest, x[i] + resp * (x0[i] - x[i]))]
        for j in range(n):
            if j == i:
                continue
            d = abs(x[i] - x[j])
            p = 0.5 ** (d / expo)
            step = resp * (x[j] - x[i])
            new = min(1.0, max(0.0, x[i] + step if d <= tol else x[i] - step))
            outcomes.append(((1 - self_interest) * p / (n - 1), new))
        stay = 1.0 - sum(q for q, _ in outcomes)
        outcomes.append((stay, x[i]))
        m1 = sum(q * v for q, v in outcomes)
        m2 = sum(q * v * v for q, v in outcomes)
        mean[i] = (m1 + (n - 1) * x[i]) / n  # agent i has the turn with probability 1/n
        second[i] = (m2 + (n - 1) * x[i] ** 2) / n
    runs = 150_000
    total = np.zeros(n)
    for seed in range(runs):
        y = x.copy()
        _ar_turns(y, x0, seed_state(np.uint64(seed)), 1, tol, resp, expo, self_interest)
        total += y
    error = np.sqrt((second - mean**2) / runs)
    assert np.all(np.abs(total / runs - mean) < 4.5 * error + 1e-12)


def test_arm_matches_independent_implementation() -> None:
    """A plain transcription of the supplement's formal specification, fed the
    same random numbers, gives the same trajectory as the engine's kernel."""
    tol, resp, expo, selfish = 0.25, 0.25, 0.1, 0.05
    rng = np.random.default_rng(5)
    x0 = rng.random(30)
    fast = x0.copy()
    _ar_turns(fast, x0, seed_state(np.uint64(77)), 20_000, tol, resp, expo, selfish)
    state = seed_state(np.uint64(77))
    slow = [float(v) for v in x0]
    n = len(slow)
    for _ in range(20_000):
        i = randint(state, n)
        if uniform(state) < selfish:
            slow[i] = slow[i] + resp * (float(x0[i]) - slow[i])
            continue
        j = randint(state, n - 1)
        j += j >= i
        if uniform(state) < (1 / 2) ** (abs(slow[i] - slow[j]) / expo):
            if abs(slow[i] - slow[j]) <= tol:
                moved = slow[i] + resp * (slow[j] - slow[i])
            else:
                moved = slow[i] - resp * (slow[j] - slow[i])
            slow[i] = max(0.0, min(1.0, moved))
    assert np.array_equal(fast, np.asarray(slow))
    assert 0.0 <= fast.min() and fast.max() <= 1.0


def test_arm_tolerance_regimes_of_fig_1() -> None:
    """Figs. 1 and 3 of the source (defaults of Table 1, 10^6 turns): 'Low
    tolerance leads to extreme polarization, intermediate tolerance
    (0.35 <= T <= 0.45) leads to small but non-zero polarization, and high
    tolerance (T >= 0.55) leads to convergence.'"""
    def polarization(tolerance: float, seed: int) -> float:
        r = unde.simulate("PM-313", params={"tolerance": tolerance}, seed=seed)
        assert r.scalars["turns"] == 1_000_000
        return float(r.scalars["polarization"])

    for tolerance in (0.05, 0.15):
        values = [polarization(tolerance, seed) for seed in range(4)]
        assert min(values) > 0.2  # the largest possible value is 0.25
    middle = [polarization(0.35, seed) for seed in range(8)]
    assert all(1e-4 < v < 0.15 for v in middle)
    for tolerance in (0.55, 0.75, 0.95):
        assert max(polarization(tolerance, seed) for seed in range(4)) < 1e-12


def test_arm_self_interest_of_fig_7() -> None:
    """Fig. 7 of the source (T = 0.25, 2.5 x 10^6 turns): without self-interest
    the population polarizes to the extreme; 'with P = 1%, the population's
    polarization is roughly halved'; for 4% to 10% it 'rarely strays from the
    low level of polarization present in the initial normal distribution'."""
    def mean_polarization(p: float) -> tuple[float, float]:
        runs = [unde.simulate("PM-313", params={"self_interest": p}, seed=seed, max_steps=25_000)
                for seed in range(6)]
        start = float(np.mean([r.node["initial_opinion"].var() for r in runs]))
        return float(np.mean([r.scalars["polarization"] for r in runs])), start

    none, start = mean_polarization(0.0)
    one, _ = mean_polarization(0.01)
    ten, _ = mean_polarization(0.10)
    assert none > 0.22
    assert 0.3 * none < one < 0.7 * none
    assert ten < 2.0 * start < 0.1


# ========================================================= PM-314 weighted median
def _median_by_definition(values: list[float], weights: list[float], own: float) -> float:
    """Definition 1 and 2 of the source's supplement, written out with exact fractions of the total."""
    total = sum(weights)
    medians = sorted({v for v in values
                      if 2 * sum(w for u, w in zip(values, weights, strict=True) if u < v) <= total
                      and 2 * sum(w for u, w in zip(values, weights, strict=True) if u > v) <= total})
    if len(medians) == 1:
        return medians[0]
    lo, hi = medians[0], medians[-1]
    return lo if own <= lo else hi if own >= hi else own


def test_median_worked_example_of_fig_1c() -> None:
    """Fig. 1(c) of the source: node 1 gives weights 0.3, 0.2, 0.1, 0.4 to the
    opinions x1 < x4 < x2 < x5 of nodes 1, 2, 4, 5; its weighted median is x2."""
    x = {1: -0.6, 4: -0.1, 2: 0.3, 5: 0.8}
    values = np.array([x[1], x[2], x[4], x[5]])
    weights = np.array([0.3, 0.2, 0.1, 0.4])
    assert weighted_median(values, weights, x[1]) == x[2]
    # through the model: node 0 plays node 1; links 0->1, 0->2, 0->3 carry 0.2, 0.1, 0.4 and its
    # self weight is 0.3; the other nodes listen to nobody and keep their opinions
    g = StaticGraph.from_edges(4, [0, 0, 0], [1, 2, 3], weights=[0.2, 0.1, 0.4], directed=True)
    start = [x[1], x[2], x[4], x[5]]
    r = unde.simulate("PM-314", g, params={"self_weight": 0.3}, initial=start, seed=1)
    assert r.stop_reason == "absorbed"
    assert list(r.node["final_opinion"]) == [x[2], x[2], x[4], x[5]]


def test_median_minimises_the_dissonance_of_proposition_1() -> None:
    """Supplement, Proposition 1: the weighted median is the minimiser of
    sum_j w_ij |z - x_j|.  Checked by brute force over all candidate values
    (the sum is piecewise linear, so a minimum lies at one of the x_j)."""
    rng = np.random.default_rng(11)
    for _ in range(400):
        m = int(rng.integers(1, 9))
        values = rng.uniform(-1, 1, m)
        weights = rng.uniform(0.05, 1.0, m)
        own = float(rng.uniform(-1, 1))
        got = weighted_median(values, weights, own)
        cost = [analytic.weighted_median_dissonance(float(z), values, weights) for z in values]
        assert got == values[int(np.argmin(cost))]
        assert analytic.weighted_median_dissonance(got, values, weights) == pytest.approx(min(cost), abs=1e-12)


def test_median_tie_rule_of_definition_2() -> None:
    """Definition 2 of the supplement: when the weighted median is not unique
    the node takes the weighted median closest to its own opinion (cases i-iii)."""
    values = np.array([3.0, 0.0, 2.0, 1.0])
    equal = np.ones(4)
    assert weighted_median(values, equal, 0.0) == 1.0  # i) own <= smallest median
    assert weighted_median(values, equal, 1.0) == 1.0
    assert weighted_median(values, equal, 3.0) == 2.0  # ii) own >= largest median
    assert weighted_median(values, equal, 2.0) == 2.0
    assert weighted_median(values, equal, 1.4) == 1.4  # iii) in between: keeps its opinion
    assert weighted_median(values, np.array([1.0, 1.0, 1.0, 1.5]), 0.0) == 1.0  # unique: weight 2.5 of 4.5
    assert weighted_median(np.array([5.0, 5.0, 7.0]), np.array([1.0, 1.0, 2.0]), 9.0) == 7.0
    assert weighted_median(np.array([5.0, 5.0, 7.0]), np.array([1.0, 1.0, 2.0]), 1.0) == 5.0
    assert weighted_median(np.empty(0), np.empty(0), 0.25) == 0.25
    rng = np.random.default_rng(3)
    for _ in range(3000):  # whole-number weights and few values: ties are common
        m = int(rng.integers(1, 7))
        vals = [float(v) for v in rng.integers(0, 4, m)]
        wts = [float(w) for w in rng.integers(1, 4, m)]
        own = float(rng.integers(0, 4)) if rng.random() < 0.7 else float(rng.uniform(0, 3))
        assert weighted_median(np.array(vals), np.array(wts), own) == _median_by_definition(vals, wts, own)


def test_median_direction_condition_of_the_supplement() -> None:
    """Supplement S2.1: x_i(t+1) > x_i(t) if and only if the weight on opinions
    above x_i exceeds 1/2, and x_i(t+1) < x_i(t) if and only if the weight on
    opinions below x_i exceeds 1/2 (own opinion included with its self weight)."""
    rng = np.random.default_rng(8)
    for _ in range(3000):
        m = int(rng.integers(1, 7))
        vals = rng.integers(0, 5, m).astype(np.float64)
        wts = rng.integers(1, 4, m).astype(np.float64)
        own = float(vals[0])  # the node's own opinion is among the values, as with a self weight
        new = weighted_median(vals, wts, own)
        total = wts.sum()
        assert (new > own) == (2 * wts[vals > own].sum() > total)
        assert (new < own) == (2 * wts[vals < own].sum() > total)


def _exact_end_states(neighbours: list[list[tuple[int, float]]], self_weight: float,
                      start: tuple[float, ...]) -> dict[tuple[float, ...], float]:
    """Probability of every end state of the weighted-median process from
    ``start``, by solving the Markov chain over all reachable states exactly
    (medians from the definition, not from the engine)."""
    n = len(start)

    def update(state: tuple[float, ...], i: int) -> tuple[float, ...]:
        values = [state[j] for j, _ in neighbours[i]] + [state[i]]
        weights = [w for _, w in neighbours[i]] + [self_weight]
        new = _median_by_definition(values, weights, state[i])
        return (*state[:i], new, *state[i + 1:])

    index = {start: 0}
    order = [start]
    moves: list[list[int]] = []
    k = 0
    while k < len(order):
        row = []
        for i in range(n):
            nxt = update(order[k], i)
            if nxt not in index:
                index[nxt] = len(order)
                order.append(nxt)
            row.append(index[nxt])
        moves.append(row)
        k += 1
    size = len(order)
    absorbing = [all(t == s for t in row) for s, row in enumerate(moves)]
    transient = [s for s in range(size) if not absorbing[s]]
    pos = {s: q for q, s in enumerate(transient)}
    a = np.eye(len(transient))
    b = np.zeros((len(transient), size))
    for s in transient:
        for t in moves[s]:
            if absorbing[t]:
                b[pos[s], t] += 1 / n
            else:
                a[pos[s], pos[t]] -= 1 / n
    hit = np.linalg.solve(a, b)[pos[0]] if not absorbing[0] else np.eye(size)[0]
    return {order[t]: float(hit[t]) for t in range(size) if hit[t] > 0}


def test_median_consensus_probability_matches_exact_markov_chain() -> None:
    """On a small weighted directed network the probabilities of the end
    states, estimated from many runs, match the exact solution of the chain."""
    edges = [(0, 1, 2.0), (0, 2, 1.0), (1, 0, 1.0), (1, 2, 1.0), (1, 3, 1.0), (2, 3, 2.0), (2, 4, 1.0),
             (3, 4, 1.0), (3, 0, 1.0), (4, 0, 1.0), (4, 1, 1.0), (4, 2, 1.0)]
    n = 5
    g = StaticGraph.from_edges(n, [u for u, *_ in edges], [v for _, v, _ in edges],
                               weights=[w for *_, w in edges], directed=True)
    neighbours: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for u, v, w in edges:
        neighbours[u].append((v, w))
    start = (0.9, -0.4, 0.1, -0.8, 0.5)
    exact = _exact_end_states(neighbours, 1.0, start)
    assert sum(exact.values()) == pytest.approx(1.0, abs=1e-10)
    p_consensus = sum(p for s, p in exact.items() if len(set(s)) == 1)
    assert 0.1 < p_consensus < 0.9 and len(exact) >= 3  # a case with something to get wrong
    runs = 1500
    seen: dict[tuple[float, ...], int] = {}
    for seed in range(runs):
        r = unde.simulate("PM-314", g, initial=list(start), seed=seed)
        assert r.stop_reason == "absorbed"
        end = tuple(float(v) for v in r.node["final_opinion"])
        seen[end] = seen.get(end, 0) + 1
        assert bool(r.scalars["consensus"]) == (len(set(end)) == 1)
    assert set(seen) <= set(exact)
    for state, p in exact.items():
        assert abs(seen.get(state, 0) / runs - p) < 4.5 * math.sqrt(p * (1 - p) / runs) + 1e-9


def test_median_keeps_initial_opinions_and_ends_in_equilibrium() -> None:
    """Supplement S2.1: x_i(t) is always one of the initial opinions.  And the
    run ends exactly when every node holds its weighted median."""
    g = erdos_renyi(300, 6.0, seed=4)
    for own in (1.0, 0.0):
        r = unde.simulate("PM-314", g, params={"self_weight": own}, seed=9)
        first, last = r.node["initial_opinion"], r.node["final_opinion"]
        assert r.stop_reason == "absorbed" and r.scalars["settled"] == 1
        assert set(last) <= set(first) and -1 <= first.min() and first.max() <= 1
        assert analytic.weighted_median_is_equilibrium(g, last, own)
        assert not analytic.weighted_median_is_equilibrium(g, first, own)
        for i in range(g.n_nodes):  # every node against the definition
            nb = g.indices[g.indptr[i]:g.indptr[i + 1]]
            values = [float(last[j]) for j in nb] + ([float(last[i])] if own else [])
            if values:
                assert _median_by_definition(values, [1.0] * len(values), float(last[i])) == last[i]
        assert r.series["distinct opinions"][0] == 300
        assert np.all(np.diff(r.series["distinct opinions"]) <= 0)
    # a node that gives itself more than all its links together never moves
    stubborn = unde.simulate("PM-314", complete(6), params={"self_weight": 5.5}, seed=2)
    assert np.array_equal(stubborn.node["final_opinion"], stubborn.node["initial_opinion"])
    assert stubborn.scalars["turns"] == 0


def test_median_consensus_is_rarer_in_larger_networks() -> None:
    """Fig. 4(a) of the source: on Watts-Strogatz networks with rewiring
    probability 1, self loops and link weights uniform on [0, 1] (Sec. 3.3),
    'consensus is less likely to be achieved in larger ... networks'.  The
    figure's values are not asserted (REGISTRY_ISSUES 12.C.2); the ordering is,
    with gaps of many standard errors."""
    def consensus_share(n: int, runs: int = 300) -> float:
        hits = 0
        for k in range(runs):
            base = watts_strogatz(n, 8, 1.0, seed=1000 * n + k)
            rng = np.random.default_rng(1000 * n + k)
            src = np.repeat(np.arange(n), np.diff(base.indptr))
            g = StaticGraph.from_edges(n, src, base.indices, weights=1.0 - rng.random(src.size),
                                       directed=True)
            r = unde.simulate("PM-314", g, params={"self_weight": 1.0 - rng.random(n)}, seed=k)
            assert r.stop_reason == "absorbed"
            hits += int(r.scalars["consensus"])
        return hits / runs

    small, medium, large = consensus_share(10), consensus_share(30), consensus_share(100)
    assert small > 0.9
    assert 0.35 < medium < 0.75  # 13 standard errors or more from both neighbours
    assert large < 0.25
    assert small > medium + 0.15 > large + 0.3


# ======================================================= PM-236 argument exchange
def test_arguments_opinion_and_similarity_of_eqs_1_to_3() -> None:
    """Eq. (1): an agent with 6 pro arguments has opinion 1, with 3 pro and 3
    con opinion 0.  Eq. (2): similarity (2 - |o_i - o_j|)/2.  Eq. (3): partner
    probabilities proportional to similarity^h."""
    r = unde.simulate("PM-236", params={"memory": 6, "pro": 6, "con": 6, "start": "uniform", "h": 3},
                      initial={"mode": "random", "count": 400}, seed=3, max_steps=1)
    assert r.scalars["events"] == 400
    opinion, n_pro = r.node["opinion"], r.node["pro_arguments"]
    assert set(n_pro) == set(range(7))
    assert np.allclose(opinion, (n_pro - (6 - n_pro)) / 6)
    assert opinion[n_pro == 6][0] == 1.0 and opinion[n_pro == 3][0] == 0.0
    assert similarity(1.0, -1.0) == 0.0 and similarity(0.3, 0.3) == 1.0 and similarity(0.0, 1.0) == 0.5
    assert analytic.argument_exchange_similarity(-0.5, 0.5) == 0.5
    o = np.array([0.0, 0.0, 1.0, -1.0, 0.5])
    # agent 0 with h = 2: similarities 1, 1/2, 1/2, 3/4 give weights 1, 1/4, 1/4, 9/16
    assert np.allclose(partner_probabilities(o, 0, 2.0), np.array([0, 16, 4, 4, 9]) / 33)
    assert np.allclose(partner_probabilities(o, 2, 1.0), np.array([2, 2, 0, 0, 3]) / 7)  # -1 never chosen
    assert np.allclose(partner_probabilities(o, 2, 0.0), np.array([1, 1, 0, 1, 1]) / 4)
    assert np.allclose(analytic.argument_exchange_partner_probabilities(o, 0, 2.0), np.array([0, 16, 4, 4, 9]) / 33)
    assert not partner_probabilities(np.array([1.0, -1.0, -1.0]), 0, 2.0).any()
    # the measure of Sec. 1.3.4: 0 at consensus, 1 (to 1/N) for two equal camps at -1 and +1
    assert bipolarization(np.full(20, 0.4)) == 0.0
    camps = np.repeat([-1.0, 1.0], 10)
    distances = [abs(a - b) for a, b in itertools.combinations(camps, 2)]
    assert bipolarization(camps) == pytest.approx(float(np.std(distances)), abs=1e-12)
    assert bipolarization(camps) == pytest.approx(1.0, abs=0.002)
    mixed = np.random.default_rng(1).integers(0, 7, 20) / 3 - 1
    assert bipolarization(mixed) == pytest.approx(
        float(np.std([abs(a - b) for a, b in itertools.combinations(mixed, 2)])), abs=1e-12)


def _hear_with_recency_vector(recency: list[int], argument: int, s: int) -> None:
    """Sec. 1.3.2 of the source, literally: the adopted argument's recency is
    set to S + 1; then every argument with non-zero recency that was more
    recent than the adopted one had been is reduced by one."""
    before = recency[argument]
    recency[argument] = s + 1
    for a in range(len(recency)):
        if recency[a] > 0 and recency[a] > before:
            recency[a] -= 1


def test_arguments_memory_matches_the_recency_vector_of_the_source() -> None:
    """The engine keeps each agent's arguments as a list from least to most
    recent.  Driven with the same arguments it agrees at every event with the
    source's recency vector, in which arguments are relevant, and in the
    opinion of Eq. (1)."""
    rng = np.random.default_rng(21)
    n_pro, n_con, s = 5, 4, 4
    start = rng.permutation(n_pro + n_con)[:s]
    memory = start.reshape(1, s).astype(np.int64)
    pro = np.array([int(np.count_nonzero(start < n_pro))], np.int64)
    recency = [0] * (n_pro + n_con)
    for rank, a in enumerate(start, 1):
        recency[int(a)] = rank
    value = [1] * n_pro + [-1] * n_con
    for _ in range(4000):
        argument = int(rng.integers(0, n_pro + n_con))
        hear(memory, pro, 0, argument, n_pro)
        _hear_with_recency_vector(recency, argument, s)
        assert sorted(recency, reverse=True)[:s + 1] == [*range(s, 0, -1), 0]  # S relevant, ranks 1..S
        assert [recency[int(a)] for a in memory[0]] == list(range(1, s + 1))
        assert recency[argument] == s  # 'attains the highest recency'
        opinion = sum(v for v, rec in zip(value, recency, strict=True) if rec > 0) / s
        assert (2 * pro[0] - s) / s == opinion


def test_arguments_one_argument_each_is_the_voter_model() -> None:
    """With one argument of each sign, one in mind (S = 1) and no homophily an
    agent simply copies a random other agent's opinion: the voter model on a
    complete graph, where the chance of ending with everyone at +1 equals the
    starting share of +1 (exact).  With homophily the two camps never talk, so
    every start is already an end state."""
    n, runs = 6, 2000
    wins = np.zeros(n + 1)
    count = np.zeros(n + 1)
    for seed in range(runs):
        r = unde.simulate("PM-236", params={"pro": 1, "con": 1, "memory": 1, "h": 0, "start": "uniform"},
                          initial={"mode": "random", "count": n}, seed=seed, max_steps=100_000)
        assert r.stop_reason == "absorbed" and r.scalars["consensus"] == 1 and r.scalars["split"] == 0
        k = round(r.scalars["initial_share_of_pro_arguments"] * n)
        count[k] += 1
        wins[k] += r.scalars["agents_at_plus_one"] == n
    assert wins[0] == 0 and wins[n] == count[n]
    for k in range(1, n):
        p = k / n
        assert count[k] > 100
        assert abs(wins[k] / count[k] - p) < 4.5 * math.sqrt(p * (1 - p) / count[k])
    held = unde.simulate("PM-236", params={"pro": 1, "con": 1, "memory": 1, "h": 2, "start": "uniform"},
                         initial={"mode": "random", "count": 40}, seed=1)
    assert held.stop_reason == "absorbed" and held.scalars["events"] == 0 and held.scalars["split"] == 1


def test_arguments_three_agents_match_exact_markov_chain() -> None:
    """Three agents, two arguments of each sign, two in mind, h = 2, uniform
    start.  The probability that the run ends split, and that it ends in
    agreement at opinion 0, from the exact Markov chain over all 12^3 states
    (built here from the source's recency vector and Eqs. 2-3) against the
    share of simulated runs."""
    n, n_pro, n_arg, s, h = 3, 2, 4, 2, 2.0
    memories = [m for m in itertools.permutations(range(n_arg), s)]  # (older, newer)
    states = list(itertools.product(memories, repeat=n))
    index = {st: k for k, st in enumerate(states)}

    def opinion(m: tuple[int, ...]) -> float:
        return sum(1 if a < n_pro else -1 for a in m) / s

    def heard(m: tuple[int, ...], a: int) -> tuple[int, ...]:
        recency = [0] * n_arg
        for rank, b in enumerate(m, 1):
            recency[b] = rank
        _hear_with_recency_vector(recency, a, s)
        return tuple(sorted((b for b in range(n_arg) if recency[b] > 0), key=lambda b: recency[b]))

    def fixed(st: tuple[tuple[int, ...], ...]) -> str | None:
        ops = [opinion(m) for m in st]
        if all(abs(o) == 1 for o in ops):
            return "split" if len(set(ops)) == 2 else "pole"
        if len({frozenset(m) for m in st}) == 1:
            return "middle"
        return None

    size = len(states)
    t = np.zeros((size, size))
    for k, st in enumerate(states):
        for i in range(n):
            w = [0.0 if j == i else (0.5 * (2 - abs(opinion(st[i]) - opinion(st[j])))) ** h for j in range(n)]
            if sum(w) == 0:
                t[k, k] += 1 / n
                continue
            for j in range(n):
                for a in st[j]:
                    new = (*st[:i], heard(st[i], a), *st[i + 1:])
                    t[k, index[new]] += (1 / n) * (w[j] / sum(w)) * (1 / s)
    assert np.allclose(t.sum(axis=1), 1.0)
    # uniform start: one of the S + 1 opinions, then a random set giving it, in a random order
    by_opinion = {o: [m for m in memories if opinion(m) == o] for o in (-1.0, 0.0, 1.0)}
    start = np.zeros(size)
    for k, st in enumerate(states):
        start[k] = math.prod(1 / 3 / len(by_opinion[opinion(m)]) for m in st)
    assert start.sum() == pytest.approx(1.0)
    kind = [fixed(st) for st in states]
    dist = start.copy()
    for _ in range(100_000):  # the kinds 'split', 'pole' and 'middle' are closed: mass only flows in
        dist = dist @ t
        if sum(dist[k] for k in range(size) if kind[k] is None) < 1e-13:
            break
    exact = {name: float(sum(dist[k] for k in range(size) if kind[k] == name))
             for name in ("split", "pole", "middle")}
    assert sum(exact.values()) == pytest.approx(1.0, abs=1e-10) and min(exact.values()) > 0.05
    runs = 2000
    got = {"split": 0, "pole": 0, "middle": 0}
    for seed in range(runs):
        r = unde.simulate("PM-236", params={"pro": 2, "con": 2, "memory": 2, "h": h, "start": "uniform"},
                          initial={"mode": "random", "count": n}, seed=seed, max_steps=1_000_000)
        assert r.stop_reason == "absorbed" and r.scalars["equilibrium"] == 1
        if r.scalars["split"]:
            got["split"] += 1
        else:
            assert r.scalars["consensus"] == 1
            got["pole" if abs(r.scalars["mean_opinion"]) == 1 else "middle"] += 1
    for name, p in exact.items():
        assert abs(got[name] / runs - p) < 4.5 * math.sqrt(p * (1 - p) / runs)


def _ends_split(h: float, seed: int) -> bool:
    """One run of the source's Fig. 3 set-up (N = 20, P = C = 20, S = 6,
    uniform start) up to the moment opinions can no longer change; whether the
    population is then split.  Uses the engine's own start and event kernel,
    in blocks of 2000 events instead of N so that many runs are affordable
    (what happens after opinions are fixed does not change the outcome)."""
    spec = unde.models.get("PM-236")
    engine = engine_for(spec.engine, spec.rule)
    params = spec.resolve_params({"pro": 20, "con": 20, "memory": 6, "h": h, "start": "uniform"})
    compiled = engine.compile(spec, unde.substrates.NoGraph(), params)
    d = engine.initialise(compiled, InitSpec(mode="random", count=20), seed).data
    while not at_equilibrium(d["memory"], d["pro"], h)[1]:
        _events(d["memory"], d["pro"], d["rng"], 2000, d["weight"], d["n_pro"])
    return bool(d["pro"].min() == 0 and d["pro"].max() == 6)


def test_arguments_split_needs_strong_homophily_as_in_fig_3() -> None:
    """Fig. 3A of the source (500 runs per value): 'When homophily strength was
    below h = 3 all runs ended in consensus'; the share of runs that ended
    split rises with h to about 0.72 at h = 8 (read from the figure; 0.58 at
    h = 7).  Checked for h = 1 and h = 8, the latter with a binomial tolerance."""
    runs = 150
    assert not any(_ends_split(1.0, seed) for seed in range(40))
    share = sum(_ends_split(8.0, seed) for seed in range(runs)) / runs
    # 0.72 read from the figure to about 0.01; 3.5 standard errors of a share of 150 runs
    assert abs(share - 0.72) < 0.01 + 3.5 * math.sqrt(0.72 * 0.28 / runs)
