"""Verification of three agent models of engine E12.

* PM-116 Minority game.  Source: Challet, Zhang, "Emergence of cooperation
  and organization in an evolutionary game", Physica A 246, 407 (1997), read
  as arXiv:adap-org/9708006v2.
* PM-173 Continuous opinions and discrete actions (CODA).  Source: Martins,
  "Continuous opinions and discrete actions in opinion dynamics problems",
  Int. J. Mod. Phys. C 19, 617 (2008), read as arXiv:0711.1199v2.
* PM-176 Kinetic exchange opinion model.  Source: Biswas, Chatterjee, Sen,
  "Disorder induced phase transition in kinetic models of opinion dynamics",
  Physica A 391, 3257 (2012), read as arXiv:1102.0902v4.

Each model is checked (a) by hand on a few agents, (b) against a calculation
that does not use the engine (a second implementation, an exact probability
or Markov chain, a closed form of the source) and (c) against numbers printed
or drawn in its source.  Values "read from a figure" were read by eye from
the rendered page; the tolerance stated with each allows for that.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import pairwise
from math import log, sqrt
from typing import Any

import numpy as np
import pytest

from unde import analytic, ensemble, models, simulate
from unde.engines import ENGINES
from unde.engines.e12_agent import AgentEngine
from unde.engines.e12_collective import _coda_sznajd, _coda_voter, _ke_meetings
from unde.engines.rng import derive_seeds
from unde.engines.stepped import SteppedState, generator
from unde.run.config import InitSpec, StopSpec
from unde.substrates import NoGraph, StaticGraph, erdos_renyi, lattice

_ENGINE = ENGINES["E12"]
assert isinstance(_ENGINE, AgentEngine)
E12: AgentEngine = _ENGINE


def _values(x: Any) -> InitSpec:
    return InitSpec(mode="values", values=[float(v) for v in x])


def _start(model: str, params: dict[str, Any], init: InitSpec | int, graph: Any = None,
           seed: int = 0) -> SteppedState:
    """A run of engine E12 at its initial condition, to be advanced step by step."""
    spec = models.get(model)
    compiled = E12.compile(spec, NoGraph() if graph is None else graph, spec.resolve_params(params))
    if isinstance(init, int):
        init = InitSpec(mode="random", count=init)
    state = E12.initialise(compiled, init, seed)
    assert isinstance(state, SteppedState)
    return state


def _advance(state: SteppedState, steps: int = 1) -> str:
    return str(E12.advance(state, StopSpec(max_steps=state.step + steps)))


def _run_seed(seed: int) -> int:
    """The seed ``simulate(..., seed=seed)`` hands to the engine."""
    return int(derive_seeds(seed, 1)[0])


# =============================================================== minority game
def test_minority_game_three_players_by_hand() -> None:
    """Three players, memory 1, two strategies each, worked by hand.

    A strategy is written [side after 'A lost', side after 'A won'] with 1 for
    side A.  Player 0 holds [1,1] and [0,0], player 1 holds [0,1] and [1,0],
    player 2 holds [0,0] and [1,1]; all start with their first strategy and the
    artificial record 'A lost'.

    Round 1: sides 1,0,0, one player at A: A is the minority, player 0 wins.
      Strategies that said A score: points (1,0), (0,1), (0,1).
    Round 2 (record 'A won'): players 1 and 2 switch to their second strategy,
      which now has more points.  Sides 1,0,1: B is the minority, player 1
      wins.  Points (1,1), (0,2), (1,1).
    Round 3 (record 'A lost'): nobody switches (a tie does not make a player
      switch).  Sides 1,1,1: everyone at A, nobody wins.  Strategies that said
      B score: points (1,2), (1,2), (2,1).
    Round 4 (record 'A lost'): players 0 and 2 switch.  Sides 0,1,0: player 1
      wins alone.
    """
    state = _start("PM-116", {"M": 1, "S": 2}, 3)
    d = state.data
    d["strategies"][:] = np.array([[[1, 1], [0, 0]], [[0, 1], [1, 0]], [[0, 0], [1, 1]]], np.int8)
    d["using"][:] = 0
    d["c"][0] = 0
    assert _advance(state, 4) == "step-limit"
    t, series, node, _events, scalars = E12.summarise(state)
    assert t.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert series["attendance at A"][1:].tolist() == [1.0, 2.0, 3.0, 1.0]
    assert series["share of winners"][1:].tolist() == pytest.approx([1 / 3, 1 / 3, 0.0, 1 / 3])
    assert series["share switching strategy"][1:].tolist() == pytest.approx([0.0, 2 / 3, 0.0, 2 / 3])
    assert d["won"].tolist() == [1, 2, 0] and d["switched"].tolist() == [1, 1, 2]
    assert d["using"].tolist() == [1, 1, 0]
    assert node["success_rate"].tolist() == [0.25, 0.5, 0.0]
    assert scalars["mean_success_rate"] == pytest.approx(0.25) and scalars["rounds"] == 4

    after_three = _start("PM-116", {"M": 1, "S": 2}, 3)
    d = after_three.data
    d["strategies"][:] = np.array([[[1, 1], [0, 0]], [[0, 1], [1, 0]], [[0, 0], [1, 1]]], np.int8)
    d["using"][:] = 0
    d["c"][0] = 0
    _advance(after_three, 3)
    assert d["points"].tolist() == [[1, 2], [1, 2], [2, 1]]


def _minority_reference(strategies: list[list[list[int]]], using: list[int], history: int,
                        draws: list[list[float]]) -> tuple[list[int], list[int], list[list[int]]]:
    """The rules of the source in plain Python: attendance of every round, rounds
    won per player and the final virtual points.  ``draws[t][i]`` is the random
    number player i uses in round t if it has to pick among several best strategies."""
    n, n_strategies, size = len(strategies), len(strategies[0]), len(strategies[0][0])
    points = [[0] * n_strategies for _ in range(n)]
    won = [0] * n
    using = list(using)
    attendance = []
    for u in draws:
        for i in range(n):
            best = max(points[i])
            if points[i][using[i]] < best:
                leaders = [s for s in range(n_strategies) if points[i][s] == best]
                using[i] = leaders[int(u[i] * len(leaders))]
        sides = [strategies[i][using[i]][history] for i in range(n)]
        at_a = sum(sides)
        minority = 1 if at_a < n - at_a else 0
        for i in range(n):
            won[i] += sides[i] == minority
            for s in range(n_strategies):
                points[i][s] += strategies[i][s][history] == minority
        history = (2 * history + minority) % size
        attendance.append(at_a)
    return attendance, won, points


@pytest.mark.parametrize(("n", "memory", "bag"), [(101, 3, 4), (51, 2, 2), (7, 1, 3), (33, 5, 6)])
def test_minority_game_matches_independent_implementation(n: int, memory: int, bag: int) -> None:
    """The engine against a second implementation that follows the text of the
    source, over 300 rounds.  The second implementation draws its strategies,
    first strategies, artificial record and tie-breaking numbers from the run's
    random stream in the order the engine does; everything else is recomputed."""
    seed, rounds = 11, 300
    rng = generator(_run_seed(seed))
    strategies = rng.integers(0, 2, size=(n, bag, 2 ** memory), dtype=np.int8).tolist()
    using = rng.integers(0, bag, size=n).tolist()
    history = int(rng.integers(0, 2 ** memory))
    draws = [rng.random(n).tolist() for _ in range(rounds)]
    attendance, won, points = _minority_reference(strategies, using, history, draws)

    r = simulate("PM-116", M=memory, S=bag, initial=n, max_steps=rounds, seed=seed)
    assert r.series["attendance at A"][1:].tolist() == [float(a) for a in attendance]
    assert r.node["points"].tolist() == won
    assert r.node["success_rate"].tolist() == pytest.approx([w / rounds for w in won])
    state = _start("PM-116", {"M": memory, "S": bag}, n, seed=_run_seed(seed))
    _advance(state, rounds)
    assert state.data["points"].tolist() == points


def test_minority_game_first_round_is_binomial() -> None:
    """Exact: in the first round every player uses a strategy drawn at random on
    a record drawn at random, and the entries of the strategy tables are fair
    coins, so the number at A is binomial(N, 1/2): mean N/2, variance N/4.

    4000 runs of one round with N = 101.  Standard errors: of the mean
    sqrt(25.25/4000) = 0.08, of the variance about 25.25 sqrt(2/3999) = 0.56;
    both tolerances are four standard errors."""
    n, runs = 101, 4000
    e = ensemble("PM-116", M=3, initial=n, n=runs, seed=2, max_steps=1)
    first = e.scalars["late_mean_attendance"]
    variance = analytic.minority_game_random_variance(n)
    assert variance == 25.25
    assert abs(first.mean() - n / 2) < 4 * sqrt(variance / runs)
    assert abs(first.var(ddof=1) - variance) < 4 * variance * sqrt(2 / (runs - 1))


def test_minority_game_points_add_up() -> None:
    """Bookkeeping that follows from the rules, recomputed from the recorded
    attendance alone: the winners of a round are the smaller of the two groups;
    a strategy's virtual points are the number of rounds in which it named the
    minority side; the average success rate is the mean minority size over N
    and cannot exceed (N - 1)/(2N)."""
    n, memory, bag, rounds = 201, 4, 3, 500
    state = _start("PM-116", {"M": memory, "S": bag}, n, seed=9)
    history = int(state.data["c"][0])
    strategies = state.data["strategies"].copy()
    _advance(state, rounds)
    _t, series, _node, _events, scalars = E12.summarise(state)
    attendance = series["attendance at A"][1:].astype(int)
    minority = np.minimum(attendance, n - attendance)
    assert series["share of winners"][1:].tolist() == pytest.approx((minority / n).tolist())
    assert int(state.data["won"].sum()) == int(minority.sum())
    assert scalars["mean_success_rate"] == pytest.approx(minority.mean() / n)
    assert scalars["best_success_rate"] <= 1.0 and scalars["worst_success_rate"] >= 0.0
    assert scalars["mean_success_rate"] <= analytic.minority_game_success_bound(n) == 100 / 201

    points = np.zeros((n, bag), np.int64)
    for at_a in attendance:
        outcome = int(2 * at_a < n)
        points += strategies[:, :, history] == outcome
        history = (2 * history + outcome) % 2 ** memory
    assert np.array_equal(points, state.data["points"])
    late = attendance[rounds // 2:]
    assert scalars["late_mean_attendance"] == pytest.approx(late.mean())
    assert scalars["late_variance_per_player"] == pytest.approx(late.var() / n)


def test_minority_game_fluctuations_of_fig_1() -> None:
    """Fig. 1: attendance at A over 1000 rounds for 1001 players with memories
    6, 8 and 10: 'the fluctuation are indeed in decreasing order'.  The figure
    does not state S; 5 is used, as in the source's other figures.

    Read from the figure: the trace stays roughly within 300-700 for M = 6,
    400-600 for M = 8 and 450-560 for M = 10 (after its first rounds).  Checked
    here on rounds 100 to 1000: the spread decreases with M in every run, and
    the middle 98 % of the attendances lies inside the band read from the
    figure, widened by 30 on each side for reading error."""
    n = 1001
    bands = {6: (300, 700), 8: (400, 600), 10: (450, 560)}
    for seed in (1, 2, 3):
        spread = []
        for memory, (low, high) in bands.items():
            r = simulate("PM-116", M=memory, initial=n, max_steps=1000, seed=seed)
            a = r.series["attendance at A"][100:]
            lo, hi = np.percentile(a, [1, 99])
            assert low - 30 <= lo and hi <= high + 30, (memory, lo, hi)
            assert abs(a.mean() - n / 2) < 15
            spread.append(float(a.std()))
        assert spread[0] > 1.4 * spread[1] > 1.4 * 1.4 * spread[2], spread
        # with M = 6 and 8 the swings are far wider than coin tossing would give (sd 15.8)
        assert spread[0] > 3 * sqrt(n / 4) and spread[1] > 2 * sqrt(n / 4)


# Fig. 3: heights of the 27 visible bars (each 10 wide), read from the figure enlarged; the
# highest is the bar at the centre.  They add up to about 10,000 rounds.
FIG_3_BARS = (20, 30, 55, 75, 120, 245, 360, 455, 455, 465, 575, 880, 1095, 1075, 870, 610, 480,
              535, 485, 395, 280, 175, 85, 55, 35, 20, 10)


def test_minority_game_histogram_of_fig_3() -> None:
    """Fig. 3: histogram of the attendance at A for N = 1001, M = 8, S = 5: a
    narrow peak at 500 on broad shoulders, far wider than coin tossing would
    give (binomial, sd 15.8).

    The bars read from the figure add up to 9940, so the figure covers 10,000
    rounds, which is the length used here.  From the bars: standard deviation
    44.6; the six central bars (60 wide) hold 51 % of the rounds; the shoulder
    bars are 42 to 46 % as high as the peak.  Tolerances: 10 % on the standard
    deviation and 0.05 on the central share, for reading the bars (a few per
    cent each) and for the difference between runs (three seeds give standard
    deviations of 45.0 to 47.7 and central shares of 0.51)."""
    n = 1001
    bars = np.array(FIG_3_BARS, float)
    centres = 10.0 * np.arange(bars.size)
    mean = (bars * centres).sum() / bars.sum()
    published_sd = float(np.sqrt((bars * (centres - mean) ** 2).sum() / bars.sum()))
    peak = int(bars.argmax())
    published_central = float(bars[peak - 2:peak + 4].sum() / bars.sum())
    assert bars.sum() == 9940 and published_sd == pytest.approx(44.6, abs=0.05)
    assert published_central == pytest.approx(0.514, abs=0.001)

    r = simulate("PM-116", M=8, initial=n, max_steps=10_000, seed=4)
    a = r.series["attendance at A"][1:]
    assert abs(a.mean() - n / 2) < 3
    assert a.std() == pytest.approx(published_sd, rel=0.10)
    assert np.mean((a > 470) & (a <= 530)) == pytest.approx(published_central, abs=0.05)
    assert np.mean((a >= 380) & (a <= 640)) > 0.98  # the figure's bars vanish beyond
    # shoulders: the bars 40 to 70 from the centre are 30 to 55 % of the highest bar
    counts, _edges = np.histogram(a, bins=np.arange(395.5, 606.5, 10))
    centre = counts[10]
    assert centre == counts.max()
    for k in (4, 5, 6, 14, 15, 16):
        assert 0.30 * centre < counts[k] < 0.55 * centre, (k, counts)
    # symmetric: the two halves hold the same share within sampling error
    assert abs(np.mean(a < n / 2) - 0.5) < 0.03
    assert r.scalars["late_variance_per_player"] > 4 * 0.25


# Fig. 5, middle curve (average over the players), read from the figure to about 0.004
FIG_5_AVERAGE = {2: 0.458, 3: 0.438, 4: 0.427, 5: 0.415, 6: 0.405, 7: 0.402, 9: 0.390}


def test_minority_game_success_rate_of_fig_5() -> None:
    """Fig. 5: success rate of the average player against the number of
    strategies S, for N = 1001 and M = 5: 'with increasing number of
    alternatives the players tend to perform worse'.

    The figure shows one run per S of unstated length; 5000 rounds are used
    here.  Tolerance 0.01: about 0.004 for reading the figure plus the
    difference between runs (0.005 between seeds at 10,000 rounds).  The best
    and the worst player of the figure are not compared: they are extremes of
    a single run of unknown length."""
    rates = {}
    for bag, published in FIG_5_AVERAGE.items():
        r = simulate("PM-116", M=5, S=bag, initial=1001, max_steps=5000, seed=bag)
        rates[bag] = r.scalars["mean_success_rate"]
        assert rates[bag] == pytest.approx(published, abs=0.01), (bag, rates[bag])
        assert r.scalars["worst_success_rate"] < rates[bag] < r.scalars["best_success_rate"] <= 0.5 + 0.02
    ordered = [rates[bag] for bag in sorted(rates)]
    assert all(a > b for a, b in pairwise(ordered)), ordered
    # more strategies, more switching
    few = simulate("PM-116", M=5, S=2, initial=1001, max_steps=2000, seed=1).scalars["mean_switching_rate"]
    many = simulate("PM-116", M=5, S=9, initial=1001, max_steps=2000, seed=1).scalars["mean_switching_rate"]
    assert many > 1.5 * few


def test_minority_game_refuses_what_the_source_excludes() -> None:
    with pytest.raises(ValueError, match="odd"):
        simulate("PM-116", M=3, initial=100, max_steps=2)
    with pytest.raises(ValueError, match="whole number"):
        simulate("PM-116", M=2.5, initial=11, max_steps=2)
    with pytest.raises(ValueError, match="<= 16"):
        simulate("PM-116", M=17, initial=11, max_steps=2)
    with pytest.raises(ValueError, match="no default"):
        simulate("PM-116", initial=11, max_steps=2)


# ======================================================================== CODA
NU = log(0.7 / 0.3)


def _csr(graph: StaticGraph) -> tuple[Any, Any]:
    return graph.indptr, graph.indices


def test_coda_two_agents_by_hand() -> None:
    """Eq. (3) on a pair of linked agents, the kernel fed with chosen draws.

    Start: log-odds 0.25 (chooses A) and -0.5 (chooses B), ν = ln(0.7/0.3) = 0.8473.
    Draw 1: agent 0 observes agent 1, sees B: 0.25 - ν = -0.597, and now chooses B.
    Draw 2: agent 1 observes agent 0, sees B: -0.5 - ν = -1.347.
    Draw 3: agent 0 observes agent 1, sees B again: -0.597 - ν = -1.445.
    One change of choice in three draws.  An agent at exactly 0 counts as
    choosing A: its observer moves up.
    """
    pair = StaticGraph.from_edges(2, [0], [1])
    x = np.array([0.25, -0.5])
    counters = np.zeros(2, np.int64)
    _coda_voter(x, *_csr(pair), np.array([0, 1, 0]), np.array([0.3, 0.9, 0.5]), NU, counters)
    assert x.tolist() == pytest.approx([0.25 - 2 * NU, -0.5 - NU])
    assert counters.tolist() == [3, 1]
    x = np.array([0.0, -5.0])
    _coda_voter(x, *_csr(pair), np.array([1]), np.array([0.0]), NU, counters)
    assert x.tolist() == pytest.approx([0.0, -5.0 + NU])

    # through the engine: two agents that agree only ever reinforce each other, one ν per draw
    r = simulate("PM-173", pair, initial=_values([0.1, 0.2]), max_steps=5, seed=1)
    assert r.node["log_odds"].sum() == pytest.approx(0.3 + 10 * NU)
    assert r.scalars["changes_of_choice"] == 0 and r.scalars["draws"] == 10 and r.t[-1] == 10.0
    assert r.scalars["share_choosing_a"] == 1.0 and r.scalars["disagreeing_links"] == 0.0
    assert r.node["steps_from_middle"].tolist() == pytest.approx((r.node["log_odds"] / NU).tolist())
    # a contrarian (alpha below 0.5, so ν below 0) moves away from what it sees
    assert analytic.coda_log_odds_step(0.3) == pytest.approx(-NU)
    x = np.array([0.1, 0.2])
    _coda_voter(x, *_csr(pair), np.array([0]), np.array([0.0]), -NU, counters)
    assert x.tolist() == pytest.approx([0.1 - NU, 0.2])


def _coda_reference(neighbours: list[list[int]], logodds: list[float], draws: list[tuple[int, float]],
                    nu: float, interaction: str) -> list[float]:
    """Secs. 3 and 4 of the source in plain Python.  Each draw is an agent and
    the number that picks one of its neighbours."""
    x = list(logodds)
    for i, u in draws:
        if not neighbours[i]:
            continue
        j = neighbours[i][int(u * len(neighbours[i]))]
        if interaction == "voter":
            x[i] += nu if x[j] >= 0 else -nu
        elif (x[i] >= 0) == (x[j] >= 0):
            shift = nu if x[i] >= 0 else -nu
            for m in sorted((set(neighbours[i]) | set(neighbours[j])) - {i, j}):
                x[m] += shift
    return x


@pytest.mark.parametrize("interaction", ["voter", "sznajd"])
@pytest.mark.parametrize("network", ["lattice", "random"])
def test_coda_matches_independent_implementation(interaction: str, network: str) -> None:
    """The engine against a second implementation over 40 steps (40 N draws), on
    a 6 x 6 periodic square lattice and on a random network with unequal degrees
    (some agents without neighbours).  The second implementation takes the
    starting probabilities and the draws from the run's random stream in the
    order the engine does: which of the two starting intervals, where inside
    it, then per step the N agents and the N numbers that pick a neighbour."""
    graph = lattice([6, 6]) if network == "lattice" else erdos_renyi(40, 2.5, seed=8)
    n, seed, steps, alpha = graph.n_nodes, 6, 40, 0.62
    rng = generator(_run_seed(seed))
    upper = rng.random(n) < 0.5
    where = rng.random(n)
    prob = np.where(upper, 0.51 + 0.09 * where, 0.4 + 0.09 * where)
    start = np.log(prob / (1 - prob)).tolist()
    assert np.all((prob >= 0.4) & (prob <= 0.6) & ((prob <= 0.49) | (prob >= 0.51)))
    draws: list[tuple[int, float]] = []
    for _ in range(steps):
        agents = rng.integers(0, n, size=n).tolist()
        draws += list(zip(agents, rng.random(n).tolist(), strict=True))
    neighbours = [graph.indices[graph.indptr[i]:graph.indptr[i + 1]].tolist() for i in range(n)]
    expected = _coda_reference(neighbours, start, draws, log(alpha / (1 - alpha)), interaction)

    r = simulate("PM-173", graph, alpha=alpha, interaction=interaction, max_steps=steps, seed=seed)
    assert r.node["initial_log_odds"].tolist() == pytest.approx(start, abs=1e-12)
    assert r.node["log_odds"].tolist() == pytest.approx(expected, abs=1e-9)
    assert r.node["choice"].tolist() == [1 if v >= 0 else -1 for v in r.node["log_odds"]]
    assert r.stop_reason == "step-limit" and r.t[-1] == steps * n


def test_coda_numbers_printed_in_the_source() -> None:
    """Numbers of Secs. 2-3 that follow from Eqs. (1)-(3).

    α = 0.7 gives ν = 0.8473; p = 0.4 is l = -0.4055; an opinion 800 steps from
    the middle is p = 4.2e-295 at α = 0.7, 1.26e-14 at α = 0.51 and 'a little
    less than 4 %' at α = 0.501; on a straight wall the mean change per update
    is ν/2 and its standard deviation (√3/2) ν."""
    assert analytic.coda_log_odds_step(0.7) == pytest.approx(0.8473, abs=5e-5)
    assert log(0.4 / 0.6) == pytest.approx(-0.4055, abs=5e-5)
    assert analytic.coda_probability_at(800, 0.7) == pytest.approx(4.2e-295, rel=0.02)
    assert analytic.coda_probability_at(800, 0.51) == pytest.approx(1.26e-14, rel=0.005)
    assert 0.038 < analytic.coda_probability_at(800, 0.501) < 0.04
    # Bayes' rule itself: prior p, likelihoods α and 1 - α, one observation of A
    p, alpha = 0.37, 0.7
    posterior = p * alpha / (p * alpha + (1 - p) * (1 - alpha))
    assert log(posterior / (1 - posterior)) == pytest.approx(log(p / (1 - p)) + analytic.coda_log_odds_step(alpha))
    mean, sd = analytic.coda_wall_drift(0.7)
    assert mean == pytest.approx(NU / 2) and sd == pytest.approx(sqrt(3) / 2 * NU)
    full = analytic.coda_wall_drift(0.7, 4, 4)
    assert full[0] == pytest.approx(NU) and full[1] == 0.0
    assert analytic.coda_wall_drift(0.7, 2, 4)[0] == 0.0  # a corner: no drift, as the source says


def test_coda_straight_wall_drift_of_sec_3() -> None:
    """Sec. 3: an agent on a straight boundary between two domains has three
    neighbours that agree with it and one that does not, so its log-odds move
    away from 0 by ν/2 per update on average with standard deviation (√3/2) ν;
    inside a domain every update adds ν.

    A 40 x 40 periodic lattice split into two bands of 20 rows, every agent
    1000 ν from the middle so that nobody changes choice.  The four boundary
    rows (160 agents) are straight walls; the other 1440 agents are interior.
    After T = 200 steps an agent has been updated K times, K binomial(200 N,
    1/N): mean 200, variance 200 (1 - 1/N).

    Interior agents: moved exactly K steps.  Wall agents: mean T/2 = 100;
    variance E[K] 3/4 + Var(K)/4 = 199.97.  Tolerances are four standard
    errors: of the mean over 160 agents sqrt(200/160) = 1.12, of the variance
    200 sqrt(2/159) = 22.4, of the interior mean sqrt(200/1440) = 0.37."""
    side, steps, far = 40, 200, 1000.0
    graph = lattice([side, side])
    row = np.arange(side * side) // side
    # the lattice generator numbers sites so that the neighbours of a site are its row and
    # column neighbours; confirm that rows 0 and 19 are boundary rows of the upper band
    sign = np.where(row < side // 2, 1.0, -1.0)
    agreeing = np.array([np.count_nonzero(sign[graph.indices[graph.indptr[i]:graph.indptr[i + 1]]] == sign[i])
                         for i in range(side * side)])
    wall = agreeing == 3
    assert np.count_nonzero(wall) == 4 * side and np.count_nonzero(agreeing == 4) == side * side - 4 * side

    r = simulate("PM-173", graph, initial=_values(sign * far * NU), max_steps=steps, seed=12)
    assert r.scalars["changes_of_choice"] == 0
    moved = sign * (r.node["log_odds"] - r.node["initial_log_odds"]) / NU
    inside = moved[~wall]
    assert np.allclose(inside, np.round(inside), atol=1e-6) and inside.min() >= 0
    assert abs(inside.mean() - steps) < 4 * sqrt(steps / inside.size)
    assert abs(inside.var() - steps) < 4 * steps * sqrt(2 / inside.size)
    mean, sd = analytic.coda_wall_drift(0.7)
    expected_mean = steps * mean / NU
    expected_var = steps * (sd / NU) ** 2 + steps * (1 - 1 / side ** 2) * (mean / NU) ** 2
    assert expected_mean == pytest.approx(100.0) and expected_var == pytest.approx(199.97, abs=0.01)
    assert abs(moved[wall].mean() - expected_mean) < 4 * sqrt(expected_var / 160)
    assert abs(moved[wall].var(ddof=1) - expected_var) < 4 * expected_var * sqrt(2 / 159)


# Fig. 2: counts of the ten bars, read from the figure (they add up to 2498 of 2500 agents);
# the bars are 178 wide and run from -890 to 890
FIG_2_BARS = (635, 75, 275, 97, 163, 145, 108, 257, 68, 675)


def test_coda_extremists_of_fig_2() -> None:
    """Figs. 1 and 2: the source's run, a 50 x 50 periodic square lattice,
    α = 0.7, the source's random start, 2,000,000 agent updates (800 per agent).

    Fig. 2 is the histogram of log-odds in units of ν at the end: 'real
    extremists, with a distance to the opposite opinion of around 800 steps are
    quite common at both sides'.  Its two outer bars hold 52 % of the agents
    (domain interiors, one step per update); the bars around ±445 stand out
    above their neighbours (straight walls, half a step per update).

    The figure is one run; four runs here give outer shares between 0.51 and
    0.57 (they depend on how much of the lattice is boundary), so the share is
    asserted within 0.12 of the figure's.  Fig. 1: domains form and the two
    choices coexist; at the start no agent is more than one step from changing."""
    graph = lattice([50, 50])
    assert sum(FIG_2_BARS) == 2498
    published_outer = (FIG_2_BARS[0] + FIG_2_BARS[-1]) / sum(FIG_2_BARS)
    assert published_outer == pytest.approx(0.524, abs=0.001)
    for seed in (0, 1, 2, 3):
        r = simulate("PM-173", graph, max_steps=800, seed=seed)
        assert r.t[-1] == 2_000_000
        start = r.node["initial_log_odds"] / NU
        assert np.abs(start).max() < 0.5  # 'one single step can change the most radical possible initial opinion'
        steps = r.node["steps_from_middle"]
        bars, _ = np.histogram(steps, bins=10, range=(-890, 890))
        assert bars.sum() >= 2495  # nearly nobody beyond the figure's axis
        assert (bars[0] + bars[-1]) / 2500 == pytest.approx(published_outer, abs=0.12)
        assert bars[2] > 2 * bars[1] and bars[2] > 2 * bars[3]
        assert bars[7] > 2 * bars[6] and bars[7] > 2 * bars[8]
        assert 800 < np.abs(steps).max() < 900
        # domains: few links join different choices, and both choices survive
        links = r.series["disagreeing links"]
        assert links[0] == pytest.approx(0.5, abs=0.03) and links[-1] < 0.2
        assert links[4] < 0.35 and links[80] < 0.2  # 10,000 and 200,000 updates, panels of Fig. 1
        assert 0.3 < r.scalars["share_choosing_a"] < 0.7


def test_coda_sznajd_six_agents_and_faster_domains() -> None:
    """Sec. 4.  A pair of neighbours that agree moves all their other
    neighbours: on the square lattice 'six agents have their opinions updated
    at once'; a pair that disagrees does nothing.  By hand on a 5 x 5 periodic
    lattice with the kernel fed a chosen pair, and on a triangle, where the
    third agent is a neighbour of both and moves once.

    Then the source's run (50 x 50, α = 0.7): domains appear much faster than
    with voter interactions (Fig. 3 against Fig. 1), and the histogram of final
    opinions has the same shape as for the voter interactions, 'with the very
    extreme opinions appearing as the most frequent ones' (Fig. 4: the two
    outer bars of ten hold 57 % of the agents).  The figure's horizontal scale
    (extremes near 1000 steps after 300,000 updates) is not reproduced: with
    six agents moved per agreeing pair an interior agent moves 720 steps in
    300,000 pairs.  The shape is therefore compared on bars scaled to the
    largest opinion."""
    graph = lattice([5, 5])
    indptr, indices = _csr(graph)
    i = 12
    j = int(indices[indptr[i]])
    others = (set(indices[indptr[i]:indptr[i + 1]].tolist()) | set(indices[indptr[j]:indptr[j + 1]].tolist())) - {i, j}
    assert len(others) == 6
    x = np.full(25, 0.1)
    counters = np.zeros(2, np.int64)
    _coda_sznajd(x, indptr, indices, np.array([i]), np.array([0.0]), NU, np.zeros(25, np.int64), counters)
    moved = np.flatnonzero(x != 0.1)
    assert set(moved.tolist()) == others and np.allclose(x[moved], 0.1 + NU)
    x[j] = -0.1  # the pair now disagrees: nothing happens
    before = x.copy()
    _coda_sznajd(x, indptr, indices, np.array([i]), np.array([0.0]), NU, np.zeros(25, np.int64), counters)
    assert np.array_equal(x, before) and counters[0] == 2
    x = np.full(25, -0.1)  # a pair that agrees on B moves the six down, and they do not change choice
    _coda_sznajd(x, indptr, indices, np.array([i]), np.array([0.0]), NU, np.zeros(25, np.int64), counters)
    assert np.allclose(x[sorted(others)], -0.1 - NU) and counters[1] == 0

    triangle = StaticGraph.from_edges(3, [0, 1, 2], [1, 2, 0])
    x = np.array([0.1, 0.2, -0.3])
    _coda_sznajd(x, *_csr(triangle), np.array([0]), np.array([0.0]), NU, np.zeros(3, np.int64), counters)
    assert x.tolist() == pytest.approx([0.1, 0.2, -0.3 + NU]) and counters[1] == 1

    big = lattice([50, 50])
    for seed in (0, 1, 2):
        voter = simulate("PM-173", big, max_steps=12, seed=seed)
        sznajd = simulate("PM-173", big, interaction="sznajd", max_steps=120, seed=seed)
        assert sznajd.t[12] == voter.t[12] == 30_000
        # after 30,000 draws (a panel of Fig. 3) Sznajd domains are as clean as voter domains much later
        assert sznajd.series["disagreeing links"][12] < 0.6 * voter.series["disagreeing links"][12]
        assert sznajd.series["disagreeing links"][-1] < 0.12
        steps = sznajd.node["steps_from_middle"]
        top = np.abs(steps).max()
        bars, _ = np.histogram(steps, bins=10, range=(-top, top))
        assert (bars[0] + bars[-1]) / 2500 == pytest.approx(0.57, abs=0.12)
        assert bars[0] > 2 * bars[1:9].max() or bars[-1] > 2 * bars[1:9].max()
        assert 720 < top < 850  # not the figure's 1000: see the docstring


def test_coda_refuses_what_it_cannot_run() -> None:
    with pytest.raises(ValueError, match="not verified on none substrates"):
        simulate("PM-173", initial=10, max_steps=1)
    with pytest.raises(ValueError, match=r"differ from 0\.5"):
        simulate("PM-173", lattice([4, 4]), alpha=0.5, max_steps=1)
    with pytest.raises(ValueError, match="one per node"):
        simulate("PM-173", lattice([4, 4]), initial=_values([0.1, 0.2]), max_steps=1)


# ============================================================ kinetic exchange
def test_kinetic_exchange_two_agents_by_hand() -> None:
    """Eq. (1) and the bound, the kernel fed with chosen meetings.

    Opinions (0.5, -0.25, 1), p = 0.3, q = 0.2: a meeting's number u gives
    μ = 0 for u < 0.2, μ = -1 for 0.2 <= u < 0.5 and μ = +1 above.
    1. agents 0 and 1, μ = +1: 0.5 - 0.25 and -0.25 + 0.5: both 0.25.
    2. agents 0 and 2, μ = -1: 0.25 - 1 = -0.75 and 1 - 0.25 = 0.75.
    3. agents 2 and 1, μ = +1: 0.75 + 0.25 = 1 and 0.25 + 0.75 = 1.
    4. agents 1 and 2, μ = +1: 1 + 1 = 2, set to 1, for both.
    5. agents 1 and 0, μ = 0: nothing.
    6. agents 1 and 2, μ = -1: 1 - 1 = 0 for both.
    Then with continuous factors: opinions (0.5, -0.5), size 0.5, negative:
    0.5 - 0.5 (-0.5) = 0.75 and -0.5 - 0.5 (0.5) = -0.75.
    """
    x = np.array([0.5, -0.25, 1.0])
    a, b = np.array([0, 0, 2, 1, 1, 1]), np.array([1, 2, 1, 2, 0, 2])
    u = np.array([0.9, 0.3, 0.6, 0.99, 0.1, 0.2])
    ones = np.ones(6)
    _ke_meetings(x[:], a[:1], b[:1], u[:1], ones[:1], 0.3, 0.2)
    assert x.tolist() == [0.25, 0.25, 1.0]
    _ke_meetings(x, a[1:2], b[1:2], u[1:2], ones[:1], 0.3, 0.2)
    assert x.tolist() == [-0.75, 0.25, 0.75]
    _ke_meetings(x, a[2:4], b[2:4], u[2:4], ones[:2], 0.3, 0.2)
    assert x.tolist() == [-0.75, 1.0, 1.0]
    _ke_meetings(x, a[4:], b[4:], u[4:], ones[:2], 0.3, 0.2)
    assert x.tolist() == [-0.75, 0.0, 0.0]
    x = np.array([0.5, -0.5])
    _ke_meetings(x, np.array([0]), np.array([1]), np.array([0.1]), np.array([0.5]), 0.3, 0.0)
    assert x.tolist() == [0.75, -0.75]

    # through the engine: states in which nothing can change end the run before any meeting
    r = simulate("PM-176", p=0.0, start="all +1", initial=5, max_steps=10)
    assert r.stop_reason == "absorbed" and r.scalars["meetings"] == 0 and r.scalars["order_parameter"] == 1.0
    r = simulate("PM-176", p=0.4, initial=_values([0, 0, 0]), max_steps=10)
    assert r.stop_reason == "absorbed" and r.scalars["meetings"] == 0
    # without negative factors opinions of one sign only grow: everyone ends at the same extreme
    r = simulate("PM-176", p=0.0, initial=_values([0.1, 0.3, 0.2, 0.05]), max_steps=200, seed=1)
    assert r.stop_reason == "absorbed" and r.node["final_opinion"].tolist() == [1.0] * 4


def _kinetic_reference(x: list[float], meetings: list[tuple[int, int, float, float]], p: float,
                       q: float) -> list[float]:
    """Eq. (1) for both agents of each meeting, in plain Python."""
    x = list(x)
    for i, j, u, size in meetings:
        mu = 0.0 if u < q else (-size if u < q + p else size)
        x[i], x[j] = max(-1.0, min(1.0, x[i] + mu * x[j])), max(-1.0, min(1.0, x[j] + mu * x[i]))
    return x


@pytest.mark.parametrize(("n", "p", "q", "interaction"), [
    (50, 0.2, 0.1, "discrete"), (31, 0.3, 0.0, "continuous"), (8, 0.6, 0.0, "discrete")])
def test_kinetic_exchange_matches_independent_implementation(n: int, p: float, q: float,
                                                             interaction: str) -> None:
    """The engine against a second implementation over 30 steps (30 N meetings).
    The second implementation takes from the run's random stream, in the order
    the engine does: the starting opinions (uniform on [-1, 1]), then per step
    the N ordered pairs of different agents, the N numbers that decide the kind
    of factor and, for continuous factors, the N sizes."""
    seed, steps = 21, 30
    rng = generator(_run_seed(seed))
    start = (2.0 * rng.random(n) - 1.0).tolist()
    meetings: list[tuple[int, int, float, float]] = []
    for _ in range(steps):
        first = rng.integers(0, n, size=n)
        second = rng.integers(0, n - 1, size=n)
        second += second >= first
        u = rng.random(n)
        size = rng.random(n) if interaction == "continuous" else np.ones(n)
        meetings += list(zip(first.tolist(), second.tolist(), u.tolist(), size.tolist(), strict=True))
    expected = _kinetic_reference(start, meetings, p, q)
    r = simulate("PM-176", p=p, q=q, interaction=interaction, initial=n, max_steps=steps, seed=seed)
    assert r.node["initial_opinion"].tolist() == start
    assert r.node["final_opinion"].tolist() == pytest.approx(expected, abs=1e-12)
    assert r.scalars["meetings"] == steps * n == r.t[-1]
    assert r.series["order parameter"][-1] == pytest.approx(abs(sum(expected)) / n)
    assert r.series["share at ±1"][-1] == pytest.approx(sum(abs(v) == 1.0 for v in expected) / n)


def _kinetic_chain(n: int, p: float, q: float, meetings: int) -> dict[tuple[int, int], float]:
    """Exact distribution of (number at +1, number at -1) among ``n`` agents with
    opinions in {-1, 0, +1} after a number of meetings, all starting at +1.

    A meeting picks an ordered pair of different agents uniformly; the factor is
    -1, 0, +1 with probabilities p, q, 1 - p - q; each of the two adds the factor
    times the other's old opinion and is kept within [-1, 1]."""
    dist: dict[tuple[int, int], float] = {(n, 0): 1.0}
    factors = ((-1, p), (0, q), (1, 1.0 - p - q))
    for _ in range(meetings):
        nxt: dict[tuple[int, int], float] = defaultdict(float)
        for (plus, minus), weight in dist.items():
            count = {1: plus, 0: n - plus - minus, -1: minus}
            for a in (1, 0, -1):
                for b in (1, 0, -1):
                    ways = count[a] * (count[b] - (a == b))
                    if ways <= 0:
                        continue
                    for mu, prob in factors:
                        if prob == 0.0:
                            continue
                        new_a = max(-1, min(1, a + mu * b))
                        new_b = max(-1, min(1, b + mu * a))
                        c = dict(count)
                        for old, new in ((a, new_a), (b, new_b)):
                            c[old] -= 1
                            c[new] += 1
                        nxt[(c[1], c[-1])] += weight * prob * ways / (n * (n - 1))
        dist = dict(nxt)
    return dist


@pytest.mark.parametrize(("n", "p", "q", "steps"), [(4, 0.3, 0.1, 3), (5, 0.15, 0.0, 4)])
def test_kinetic_exchange_matches_exact_markov_chain(n: int, p: float, q: float, steps: int) -> None:
    """The discrete model on a few agents is a Markov chain on the numbers of
    agents at +1 and at -1; its distribution after steps x N meetings is
    computed exactly and compared with 6000 runs of the engine: the expected
    order parameter (tolerance four standard errors of the sample mean) and the
    probability of every value of the mean opinion (four binomial standard
    errors, plus 1e-3 for values that are almost never reached)."""
    runs = 6000
    exact = _kinetic_chain(n, p, q, steps * n)
    assert sum(exact.values()) == pytest.approx(1.0)
    e = ensemble("PM-176", p=p, q=q, start="all +1", initial=n, n=runs, seed=5, max_steps=steps)
    order = e.scalars["order_parameter"]
    expected = sum(w * abs(plus - minus) / n for (plus, minus), w in exact.items())
    spread = sqrt(sum(w * (abs(plus - minus) / n - expected) ** 2 for (plus, minus), w in exact.items()))
    assert abs(order.mean() - expected) < 4 * spread / sqrt(runs)
    by_mean: dict[int, float] = defaultdict(float)
    for (plus, minus), w in exact.items():
        by_mean[plus - minus] += w
    observed = np.round(e.scalars["mean_opinion"] * n).astype(int)
    for value, prob in by_mean.items():
        share = float(np.mean(observed == value))
        assert abs(share - prob) < 4 * sqrt(prob * (1 - prob) / runs) + 1e-3, (value, share, prob)


def test_kinetic_exchange_formulas_of_the_source() -> None:
    """Eqs. (4)-(8), (11) and (13) as printed, against the functions used here.

    Eq. (7) as printed, O = [1 - 3p + 2p² + sqrt(1 - 6p + 9p² - 4p³)]/(1 - p)²
    + (2p - 1)/(1 - p), equals sqrt(1 - 4p)/(1 - p).  Eq. (6) for f_1 and
    Eq. (4) for f_0 satisfy the flux balance stated before Eq. (6).  Eq. (8),
    Eq. (7) rewritten in x = 1/4 - p, is misprinted: its square root holds
    9x/4 - 3x² where 9x/4 + 6x² + 4x³ is needed; with the correction it equals
    Eq. (7), as printed it does not (it still vanishes like sqrt(x))."""
    for p in (0.01, 0.05, 0.1, 0.2, 0.24):
        root = sqrt(1 - 6 * p + 9 * p ** 2 - 4 * p ** 3)
        eq7 = (1 - 3 * p + 2 * p ** 2 + root) / (1 - p) ** 2 + (2 * p - 1) / (1 - p)
        assert analytic.kinetic_exchange_order_parameter(p) == pytest.approx(eq7, abs=1e-12)
        f1 = (1 - 3 * p + 2 * p ** 2 + root) / (2 * (1 - 2 * p + p ** 2))  # Eq. (6)
        f0 = analytic.kinetic_exchange_neutral_share(p)
        assert f0 == pytest.approx(p / (1 - p))  # Eq. (4)
        minus = 1 - f1 - f0
        out_of_plus = p * f1 ** 2 + (1 - p) * f1 * minus
        into_plus = (1 - p) * f0 * f1 + p * f0 * minus
        assert out_of_plus == pytest.approx(into_plus, abs=1e-12)
        assert f1 - minus == pytest.approx(eq7, abs=1e-12)

        x = 0.25 - p
        head = 3 / 8 + 2 * x + 2 * x ** 2
        denominator = 9 / 16 + 3 * x / 2 + x ** 2
        tail = (2 * x + 0.5) / (0.75 + x)
        corrected = (head + sqrt(9 * x / 4 + 6 * x ** 2 + 4 * x ** 3)) / denominator - tail
        printed = (head + sqrt(9 * x / 4 - 3 * x ** 2)) / denominator - tail
        assert corrected == pytest.approx(eq7, abs=1e-12)
        assert printed < eq7 and (eq7 - printed > 1e-3 or x < 0.02)
    # at the critical point all three shares are 1/3 (after Eq. 5), and O vanishes as sqrt(x)
    assert analytic.kinetic_exchange_critical_p() == 0.25
    assert 0.25 / (1 - 0.25) == pytest.approx(1 / 3)
    assert analytic.kinetic_exchange_order_parameter(0.25) == 0.0 == analytic.kinetic_exchange_order_parameter(0.4)
    assert analytic.kinetic_exchange_neutral_share(0.3) == pytest.approx(1 / 3)
    small = 1e-6
    assert analytic.kinetic_exchange_order_parameter(0.25 - small) / sqrt(small) == pytest.approx(8 / 3, rel=1e-3)
    # Eq. (13): p_c = (1 - q)/4, where Eq. (11) gives f_0 = 1/3
    for q in (0.0, 0.2, 0.6, 1.0):
        pc = analytic.kinetic_exchange_critical_p(q)
        assert pc == pytest.approx((1 - q) / 4)
        if q < 1:
            assert pc / (1 - pc - q) == pytest.approx(1 / 3)
    assert analytic.kinetic_exchange_binder_cumulant(1.0, 1.0) == pytest.approx(2 / 3)


def test_kinetic_exchange_steady_state_of_eqs_4_and_7() -> None:
    """Discrete factors, N = 4096 (the size of the source's Fig. 1), all agents
    starting at +1, 400 steps; averages over the last 200.

    Below p_c = 1/4 the order parameter is sqrt(1 - 4p)/(1 - p) (Eq. 7) and the
    share at 0 is p/(1 - p) (Eq. 4); above, the shares at -1, 0, +1 are 1/3
    each, so the condensate fraction is 2/3 (text after Eq. 8), and the order
    parameter is of the order 1/sqrt(N).

    The formulas hold for infinitely many agents.  Tolerances: 0.004 on the
    shares throughout and on O for p up to 0.15; 0.01 on O at p = 0.2, where
    the nearby transition rounds the curve in a finite population (the
    deviation found is 0.003)."""
    n = 4096
    for p in (0.05, 0.1, 0.15, 0.2):
        s = simulate("PM-176", p=p, start="all +1", initial=n, max_steps=400, seed=1).scalars
        tolerance = 0.004 if p <= 0.15 else 0.01
        assert s["late_mean_order_parameter"] == pytest.approx(analytic.kinetic_exchange_order_parameter(p),
                                                               abs=tolerance), p
        assert s["late_mean_neutral_share"] == pytest.approx(p / (1 - p), abs=0.004), p
        assert s["late_mean_extreme_share"] == pytest.approx(1 - p / (1 - p), abs=0.004), p
    for p in (0.3, 0.4, 0.6):
        s = simulate("PM-176", p=p, start="all +1", initial=n, max_steps=400, seed=1).scalars
        assert s["late_mean_neutral_share"] == pytest.approx(1 / 3, abs=0.004), p
        assert s["late_mean_extreme_share"] == pytest.approx(2 / 3, abs=0.004), p
        assert s["late_mean_order_parameter"] < 3 / sqrt(n) + 0.02 * (p == 0.3), p

    # the start does not matter (Sec. 3): from uniform opinions the same order parameter is
    # reached, with either sign, and only the opinions -1, 0, +1 are left (Fig. 1c)
    r = simulate("PM-176", p=0.1, initial=n, max_steps=400, seed=1)
    assert r.scalars["late_mean_order_parameter"] == pytest.approx(sqrt(0.6) / 0.9, abs=0.004)
    assert set(np.unique(r.node["final_opinion"]).tolist()) == {-1.0, 0.0, 1.0}
    assert np.unique(r.node["initial_opinion"]).size == n
    signs = [np.sign(simulate("PM-176", p=0.1, initial=1024, max_steps=200, seed=k).scalars["mean_opinion"])
             for k in range(12)]
    assert -1.0 in signs and 1.0 in signs
    # above p_c with the uniform start all opinion values stay in use (Fig. 1c, p = 0.6)
    r = simulate("PM-176", p=0.6, interaction="continuous", initial=n, max_steps=200, seed=1)
    inner = np.abs(r.node["final_opinion"]) < 1
    assert np.unique(r.node["final_opinion"][inner]).size > 0.5 * n


def test_kinetic_exchange_dilution_of_eq_11() -> None:
    """Sec. 4: a fraction q of meetings has no influence.  In the ordered phase
    the share at 0 is p/(1 - p - q) (Eq. 11); the phase boundary is
    p_c = (1 - q)/4 (Eq. 13), beyond which the shares are 1/3 each.  N = 4096,
    600 steps, averages over the last 300; tolerance 0.004 as above."""
    n = 4096
    for p, q in ((0.1, 0.2), (0.05, 0.5), (0.1, 0.4)):
        assert p < analytic.kinetic_exchange_critical_p(q)
        s = simulate("PM-176", p=p, q=q, start="all +1", initial=n, max_steps=600, seed=1).scalars
        assert s["late_mean_neutral_share"] == pytest.approx(p / (1 - p - q), abs=0.004), (p, q)
        assert s["late_mean_order_parameter"] > 0.5
    # p = 0.2 is ordered without dilution (p_c = 0.25) and disordered with q = 0.4 (p_c = 0.15)
    s = simulate("PM-176", p=0.2, q=0.4, start="all +1", initial=n, max_steps=600, seed=1).scalars
    assert s["late_mean_neutral_share"] == pytest.approx(1 / 3, abs=0.004)
    assert s["late_mean_order_parameter"] < 3 / sqrt(n)
    with pytest.raises(ValueError, match="at most 1"):
        simulate("PM-176", p=0.7, q=0.4, initial=10, max_steps=1)
    with pytest.raises(ValueError, match="discrete factors only"):
        simulate("PM-176", p=0.2, q=0.1, interaction="continuous", initial=10, max_steps=1)
    with pytest.raises(ValueError, match="not verified on static substrates"):
        simulate("PM-176", lattice([4, 4]), p=0.2, max_steps=1)


def _binder(n: int, p: float, runs: int, steps: int, seed: int) -> tuple[float, float]:
    """Binder cumulant of the continuous model with ``n`` agents, from the second
    and fourth moments of the order parameter over the second half of ``runs``
    runs, and its jackknife standard error over the runs."""
    e = ensemble("PM-176", p=p, interaction="continuous", initial=n, n=runs, seed=seed, max_steps=steps)
    m2 = e.scalars["late_mean_order_parameter_squared"]
    m4 = e.scalars["late_mean_order_parameter_fourth"]
    value = analytic.kinetic_exchange_binder_cumulant(float(m2.mean()), float(m4.mean()))
    leave_one_out = [analytic.kinetic_exchange_binder_cumulant(float(np.delete(m2, k).mean()),
                                                               float(np.delete(m4, k).mean()))
                     for k in range(runs)]
    return value, float(sqrt((runs - 1) * np.var(leave_one_out)))


def test_kinetic_exchange_continuous_transition() -> None:
    """Sec. 3, continuous factors: the source locates the transition where the
    Binder cumulants of different sizes cross, 'p_c = 0.3404 ± 0.0002, and
    U* = 0.284 ± 0.004', and reports a condensate fraction of about 0.22 beyond it.

    The source does not write out the continuous distribution; this checks the
    reading used (size uniform on [0, 1], negative with probability p).

    * At p = 0.3404 the cumulant is the published U* for N = 128 and for
      N = 512 (40 runs of 2000 steps each, second half; tolerance four
      jackknife standard errors plus the source's 0.004).  With 60 runs of 4000
      steps the values found were 0.283 ± 0.007 and 0.284 ± 0.010.
    * The curves cross there: below (p = 0.30) the larger system has the
      larger cumulant, above (p = 0.38) the smaller.
    * Beyond the transition the share of agents at ±1 is 0.227 at p = 0.4 and
      p = 0.6 (N = 4096), against the source's 'f_c0 ≃ 0.22'; no agent sits at
      exactly 0.
    """
    for n in (128, 512):
        value, error = _binder(n, 0.3404, 40, 2000, seed=3)
        assert abs(value - 0.284) < 4 * error + 0.004, (n, value, error)
        assert error < 0.03
    below = [_binder(n, 0.30, 16, 1000, seed=4)[0] for n in (128, 512)]
    above = [_binder(n, 0.38, 16, 1000, seed=4)[0] for n in (128, 512)]
    assert below[1] > below[0] > 0.45, below
    assert above[1] < above[0] < 0.2, above
    for p in (0.4, 0.6):
        s = simulate("PM-176", p=p, interaction="continuous", initial=4096, max_steps=600, seed=1).scalars
        assert s["late_mean_extreme_share"] == pytest.approx(0.22, abs=0.01), p
        assert s["late_mean_neutral_share"] == 0.0
        assert s["late_mean_order_parameter"] < 3 / sqrt(4096)
    ordered = simulate("PM-176", p=0.2, interaction="continuous", initial=4096, max_steps=600, seed=1).scalars
    assert ordered["late_mean_order_parameter"] > 0.7
