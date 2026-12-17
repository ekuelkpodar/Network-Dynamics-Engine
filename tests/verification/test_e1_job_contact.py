"""The job-contact network (PM-317; Calvo-Armengol and Jackson 2004).

Checked against: the one-period probabilities of the source's Sec. I worked
by hand (its Example 1); the closed form for an agent without contacts, which
is the one number of the source's Fig. 2 that is not from a simulation
(0.132); a chain for two linked agents written out by hand; the exact Markov
chain on the source's small networks; and the unemployment rates the source
prints for those networks, which come from its authors' simulations.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

import unde
import unde.analytic as an
from unde.engines.e1_jobs import period
from unde.engines.rng import seed_state

A, B = 0.100, 0.015  # Example 2: 'let a = 0.100 and b = 0.015'
SPEC = unde.models.get("PM-317")


def _graph(n: int, edges: list[tuple[int, int]]) -> unde.StaticGraph:
    return unde.StaticGraph.from_edges(n, [e[0] for e in edges], [e[1] for e in edges])


ONE_LINK = _graph(4, [(0, 1)])
CIRCLE4 = unde.graphs.ring(4)
COMPLETE4 = unde.graphs.complete(4)
CIRCLE8 = unde.graphs.ring(8)
COMPLETE8 = unde.graphs.complete(8)
#: Fig. 4, 'a network with a bridge': agents 1 to 10 are nodes 0 to 9; 1-6 is the bridge
BRIDGE = _graph(10, [(0, 1), (0, 4), (0, 5), (1, 2), (1, 3), (2, 3), (2, 4), (3, 4),
                     (5, 6), (5, 9), (6, 7), (6, 8), (7, 8), (7, 9), (8, 9)])
#: Fig. 5, upper network: the circle of eight with its four diameters
DIAMETERS = _graph(8, [(i, (i + 1) % 8) for i in range(8)] + [(i, i + 4) for i in range(4)])


def _mean_path_length(graph: unde.StaticGraph) -> float:
    total = sum((t + 1) * int(c) for i in range(graph.n_nodes)
                for t, c in enumerate(an.connections_distance_counts(graph, i)))
    return total / (graph.n_nodes * (graph.n_nodes - 1))


def test_networks_are_those_of_the_figures() -> None:
    assert np.all(BRIDGE.out_degree == 3) and np.all(DIAMETERS.out_degree == 3)
    # Example 3: the acquaintances of agent 3 are on average 4/3 apart, those of agent 1 are 2 apart
    def apart(node: int) -> float:
        friends = BRIDGE.indices[BRIDGE.indptr[node]:BRIDGE.indptr[node + 1]]
        dist = []
        for u, v in itertools.combinations(friends, 2):
            counts = np.cumsum(an.connections_distance_counts(BRIDGE, int(u)))
            # distance of v from u: found by removing nodes level by level
            level, seen, frontier = 0, {int(u)}, {int(u)}
            while int(v) not in seen:
                frontier = {int(w) for x in frontier
                            for w in BRIDGE.indices[BRIDGE.indptr[x]:BRIDGE.indptr[x + 1]]} - seen
                seen |= frontier
                level += 1
            assert counts[-1] == 9
            dist.append(level)
        return float(np.mean(dist))

    assert apart(2) == pytest.approx(4 / 3) and apart(0) == pytest.approx(2.0)
    assert _mean_path_length(DIAMETERS) == pytest.approx(1.571, abs=5e-4)  # Fig. 5


def test_one_period_from_example_1_matches_the_formula_of_section_1() -> None:
    """Example 1: three agents in a line, only the middle one employed.  Agent 1 gets a job when
    it hears of one itself (a) or when agent 2 hears of one and picks it (a / 2); with agent 3
    the same, and agent 2 can pick only one of them: 'the employment states s_1t and s_3t are
    negatively correlated'."""
    line = unde.graphs.path(3)
    a, b = 0.4, 0.2  # large values, so that every outcome is frequent
    one = 1 - (1 - a) * (1 - a / 2)       # agent 1 is hired
    both = (1 - a) * a * a + a * a        # agents 1 and 3 are both hired
    assert both - one * one < 0           # negatively correlated before the breakups
    hear = an.job_contact_hearing_probability(line, [0, 1, 0], a)
    assert hear == pytest.approx([one, 0.0, one])
    # the exact chain has the same row; agents 1 and 3 end employed with these probabilities
    row = an.job_contact_transition_matrix(line, a, b)[0b010]
    keep = 1 - b
    assert row[[0b001, 0b011, 0b101, 0b111]].sum() == pytest.approx(one * keep)
    assert row[[0b101, 0b111]].sum() == pytest.approx(both * keep * keep)
    assert row.sum() == pytest.approx(1.0)
    # the engine's period, many times from that state
    indptr, indices = line.indptr.astype(np.int64), line.indices.astype(np.int64)
    rng, trials = seed_state(np.uint64(12345)), 400_000
    counts = np.zeros(8)
    hired, idle = np.zeros(3, np.int8), np.zeros(3, np.int64)
    for _ in range(trials):
        s = np.array([0, 1, 0], np.int8)
        period(indptr, indices, s, hired, a, b, rng, idle)
        counts[s[0] + 2 * s[1] + 4 * s[2]] += 1
    freq = counts / trials
    # every one of the 8 outcomes within 4.5 standard errors (8 comparisons)
    assert np.all(np.abs(freq - row) < 4.5 * np.sqrt(row * (1 - row) / trials))
    assert not hired.any()
    # through the model: one period from the same state
    runs = unde.ensemble(SPEC, line, {"arrival": a, "breakup": b, "start": "chosen-employed"}, n=4000,
                         seed=3, max_steps=1, initial=unde.InitSpec(mode="nodes", nodes=[1]))
    expected = keep * (1 + 2 * one)
    spread = math.sqrt(3.0 / 4000)  # the number employed lies between 0 and 3: variance below 3
    assert abs(runs.scalars["final_employed"].mean() - expected) < 4 * spread


def test_agent_without_contacts_is_unemployed_13_2_percent_of_the_time() -> None:
    """Fig. 2, first row: Prob(s_1 = 0) = 0.132 with no links ('the limit numbers are obtained
    analytically').  An agent alone is a two-state chain: unemployed to employed with probability
    a (1 - b), employed to unemployed with probability b."""
    exact = B / (B + A * (1 - B))
    assert an.job_contact_isolated_unemployment(A, B) == pytest.approx(exact)
    assert round(exact, 3) == 0.132
    # the other reading (a new job cannot be lost in its first period) does not give the printed number
    assert round(B / (A + B), 3) == 0.130
    empty = unde.StaticGraph.from_edges(400, [], [])
    run = unde.simulate(SPEC, empty, seed=7, max_steps=6000)
    # variance of the time average of a two-state chain: pi (1 - pi) (1 + rho) / (1 - rho) / T
    rho = 1 - B - A * (1 - B)
    periods = 3000 * 400  # the second half of the run, 400 independent agents
    se = math.sqrt(exact * (1 - exact) * (1 + rho) / (1 - rho) / periods)
    assert abs(run.scalars["late_mean_unemployment_rate"] - exact) < 4 * se
    assert se < 0.0015


def test_two_linked_agents_against_a_chain_written_out_by_hand() -> None:
    """States (agent 1, agent 2).  From (0,0) each gets a job with probability a; from (1,0) agent
    2 gets one with probability 1 - (1 - a)^2 (its own news or agent 1's); from (1,1) all news is
    lost.  Then every employed agent keeps the job with probability 1 - b."""
    k = 1 - B
    pair = 1 - (1 - A) ** 2
    hired = {  # before the breakups: probabilities of (1,1), (1,0), (0,1), (0,0)
        (0, 0): [A * A, A * (1 - A), (1 - A) * A, (1 - A) ** 2],
        (1, 0): [pair, 1 - pair, 0.0, 0.0],
        (0, 1): [pair, 0.0, 1 - pair, 0.0],
        (1, 1): [1.0, 0.0, 0.0, 0.0],
    }
    after = {  # the breakups, from each of the four
        (1, 1): {(1, 1): k * k, (1, 0): k * B, (0, 1): B * k, (0, 0): B * B},
        (1, 0): {(1, 0): k, (0, 0): B},
        (0, 1): {(0, 1): k, (0, 0): B},
        (0, 0): {(0, 0): 1.0},
    }
    order = [(1, 1), (1, 0), (0, 1), (0, 0)]
    chain = np.zeros((4, 4))
    for s, probs in hired.items():
        for middle, p in zip(order, probs, strict=True):
            for end, q in after[middle].items():
                chain[order.index(s), order.index(end)] += p * q
    assert chain.sum(axis=1) == pytest.approx(1.0)
    values, vectors = np.linalg.eig(chain.T)
    mu = np.real(vectors[:, np.argmax(np.real(values))])
    mu /= mu.sum()
    idle = mu[2] + mu[3]  # agent 1 unemployed
    assert idle == pytest.approx(0.0786, abs=5e-5)
    pair_graph = _graph(2, [(0, 1)])
    exact = an.job_contact_steady_state(pair_graph, A, B)
    assert exact["unemployment"] == pytest.approx(idle, rel=1e-10)
    both_employed = mu[0]
    corr = (both_employed - (1 - idle) ** 2) / (idle * (1 - idle))
    assert exact["correlation"][0, 1] == pytest.approx(corr, rel=1e-9) and corr > 0
    run = unde.simulate(SPEC, pair_graph, seed=11, max_steps=400_000)
    se = math.sqrt(exact["time_average_variance"][0] / 400_000)
    assert np.all(np.abs(run.node["share_of_periods_unemployed"] - idle) < 4 * se) and se < 0.0015


@pytest.mark.parametrize(("graph", "seed"), [(CIRCLE4, 1), (COMPLETE4, 2), (BRIDGE, 3), (DIAMETERS, 4)],
                         ids=["circle4", "complete4", "bridge", "diameters"])
def test_long_runs_match_the_exact_chain(graph: unde.StaticGraph, seed: int) -> None:
    """Every agent's share of periods unemployed against the exact chain, within 4.5 standard
    errors of a time average of this length (computed from the chain itself)."""
    periods = 300_000
    exact = an.job_contact_steady_state(graph, A, B)
    run = unde.simulate(SPEC, graph, seed=seed, max_steps=periods)
    se = np.sqrt(exact["time_average_variance"] / periods)
    assert np.all(np.abs(run.node["share_of_periods_unemployed"] - exact["unemployment"]) < 4.5 * se)
    assert np.all(se < 0.0015)
    assert run.scalars["mean_unemployment_rate"] == pytest.approx(exact["unemployment"].mean(), abs=4.5 * se.max())
    assert run.stop_reason == "step-limit" and len(run.t) == periods + 1


def test_orderings_of_figures_2_3_5_and_example_3_in_the_exact_chain() -> None:
    """What the source reads off its simulated numbers, checked in the exact chain at the stated
    a = 0.100, b = 0.015."""
    state = {name: an.job_contact_steady_state(g, A, B) for name, g in (
        ("one link", ONE_LINK), ("circle4", CIRCLE4), ("complete4", COMPLETE4), ("circle8", CIRCLE8),
        ("complete8", COMPLETE8), ("bridge", BRIDGE), ("diameters", DIAMETERS))}
    idle = {name: s["unemployment"] for name, s in state.items()}
    alone = an.job_contact_isolated_unemployment(A, B)
    # Fig. 2: 'adding more links further decreases the unemployment rate, but with a decreasing
    # marginal impact'; the two agents without links are as if alone
    assert alone > idle["one link"][0] > idle["circle4"][0] > idle["complete4"][0]
    assert alone - idle["one link"][0] > idle["one link"][0] - idle["circle4"][0] > \
        idle["circle4"][0] - idle["complete4"][0]
    assert idle["one link"][2:] == pytest.approx(alone, rel=1e-9)
    # 'it drops by more than a third'
    assert idle["one link"][0] < alone * 2 / 3
    # Fig. 3 and the text: lower in a complete four-person network than in an eight-person circle
    assert idle["circle8"][0] > idle["complete4"][0] > idle["complete8"][0]
    # correlation: higher for direct than for indirect connections, falling with distance, positive
    c4, c8 = state["circle4"]["correlation"], state["circle8"]["correlation"]
    assert c4[0, 1] > c4[0, 2] > 0
    assert c8[0, 1] > c8[0, 2] > c8[0, 3] > c8[0, 4] > 0
    assert state["one link"]["correlation"][0, 1] > c4[0, 1]  # falls with the number of links
    for name in ("complete4", "complete8", "bridge", "diameters"):
        off = state[name]["correlation"][~np.eye(len(idle[name]), dtype=bool)]
        assert np.all(off > 0)  # Proposition 1's statement, here without subdividing the periods
    # Example 3: agents 1 and 6 lowest, then 2, 5, 7, 10, and 3, 4, 8, 9 'the worst off'
    b = idle["bridge"]
    assert b[[0, 5]].max() < b[[1, 4, 6, 9]].min() and b[[1, 4, 6, 9]].max() < b[[2, 3, 7, 8]].min()
    assert b[[0, 5]] == pytest.approx(b[0]) and b[[2, 3, 7, 8]] == pytest.approx(b[2])
    # the exact values at the stated rates (the printed ones, from simulations, are higher)
    got = [idle["one link"][0], idle["circle4"][0], idle["complete4"][0], idle["circle8"][0],
           idle["complete8"][0], b[0], b[1], b[2], idle["diameters"][0]]
    assert got == pytest.approx([0.0786, 0.0568, 0.0466, 0.0565, 0.0291, 0.0453, 0.0457, 0.0460, 0.0453],
                                abs=5e-5)


#: printed: Fig. 2 (rows 2-4), Fig. 3, Example 3 (agents 1, 2 and 3), Fig. 5 (upper network)
PRINTED = [("one link", ONE_LINK, 0, 0.083), ("circle4", CIRCLE4, 0, 0.063), ("complete4", COMPLETE4, 0, 0.050),
           ("circle8", CIRCLE8, 0, 0.060), ("complete8", COMPLETE8, 0, 0.030), ("bridge 1", BRIDGE, 0, 0.047),
           ("bridge 2", BRIDGE, 1, 0.048), ("bridge 3", BRIDGE, 2, 0.050), ("diameters", DIAMETERS, 0, 0.048)]


def test_printed_unemployment_rates_at_the_rates_of_the_authors_program() -> None:
    """The source's numbers for networks with links are 'obtained from simulations' over 'a large
    number of periods (hundreds of thousands)' (footnote 8).  At the stated a = 0.100, b = 0.015
    the exact chain lies below every one of them.  The authors' program, as far as its text could
    be read, compares random whole numbers from 0 to 1000 with 900 and with 15, which gives an
    arrival probability of 100/1001 and a breakup probability of 16/1001.  With those two values
    the exact chain agrees with every printed number within its rounding plus three standard
    errors of a simulation of 200,000 periods."""
    a_program, b_program = 100 / 1001, 16 / 1001
    stated, program, allowed = [], [], []
    cache: dict[tuple[str, float], dict[str, np.ndarray]] = {}
    for name, graph, agent, printed in PRINTED:
        key = name.split()[0]
        for b in (B, b_program):
            if (key, b) not in cache:
                cache[key, b] = an.job_contact_steady_state(graph, A if b == B else a_program, b)
        stated.append(cache[key, B]["unemployment"][agent] - printed)
        program.append(cache[key, b_program]["unemployment"][agent] - printed)
        allowed.append(0.0005 + 3 * math.sqrt(cache[key, b_program]["time_average_variance"][agent] / 200_000))
    stated_gap, program_gap = np.array(stated), np.array(program)
    assert np.all(np.abs(program_gap) < np.array(allowed))
    assert np.all(stated_gap < -0.0005)  # at the stated rates: below every printed number, beyond rounding
    # root mean square gap: 0.0011 at the program's rates, 0.0036 at the stated ones (measured)
    assert np.sqrt(np.mean(program_gap**2)) < np.sqrt(np.mean(stated_gap**2))
    assert program_gap.min() < 0 < program_gap.max()  # no longer all on one side


def test_employment_of_linked_agents_is_positively_correlated() -> None:
    """Proposition 1 in a run: on the complete network of four the number of employed agents
    varies more than it would if the agents were independent, by the amount the exact chain gives."""
    exact = an.job_contact_steady_state(COMPLETE4, A, B)
    u = exact["unemployment"][0]
    independent = 4 * u * (1 - u)
    with_links = independent + 12 * exact["correlation"][0, 1] * u * (1 - u)
    assert with_links > 1.07 * independent
    estimates = []
    for seed in range(10):
        run = unde.simulate(SPEC, COMPLETE4, seed=100 + seed, max_steps=200_000)
        estimates.append(float(np.var(run.series["employed"][1000:])))
    mean, se = float(np.mean(estimates)), float(np.std(estimates, ddof=1) / math.sqrt(10))
    assert abs(mean - with_links) < 4 * se       # agrees with the exact chain
    assert mean - independent > 4 * se           # and is above the value for independent agents
