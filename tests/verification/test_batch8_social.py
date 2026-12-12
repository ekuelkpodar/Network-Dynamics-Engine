"""Verification of three agent models of engine E12.

* PM-052 Bayesian information cascade.  Source: Bikhchandani, Hirshleifer,
  Welch, "A Theory of Fads, Fashion, Custom, and Cultural Change as
  Informational Cascades", J. Political Economy 100, 992 (1992), Sec. II.A.
* PM-238 Civil violence model.  Source: Epstein, "Modeling civil violence: An
  agent-based computational approach", PNAS 99, 7243 (2002), read as the
  working paper of the same title (Epstein, Steinbruner, Parker, 2001).
* PM-104 Limited-attention meme competition.  Source: Weng, Flammini,
  Vespignani, Menczer, "Competition among memes in a world with limited
  attention", Scientific Reports 2, 335 (2012).

Each model is checked (a) by hand on a few agents, (b) against a second
implementation written differently that is fed the same random numbers, and
(c) against an exact probability, a closed form or a number of its source.
Statistical tolerances are 4.5 standard errors of the quantity compared
(a false alarm about once in 150,000 comparisons), computed in each test.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any

import numpy as np
import pytest

from unde import analytic, ensemble, models, simulate
from unde.engines import ENGINES
from unde.engines import rng as xrng
from unde.engines.e12_agent import AgentEngine
from unde.engines.e12_social import (
    ACTIVE,
    JAILED,
    QUIET,
    _cv_period,
    _meme_selections,
    vision_offsets,
)
from unde.engines.stepped import SteppedState
from unde.run.config import InitSpec, StopSpec
from unde.substrates import NoGraph, StaticGraph, directed_random, erdos_renyi

_ENGINE = ENGINES["E12"]
assert isinstance(_ENGINE, AgentEngine)
E12: AgentEngine = _ENGINE

Z = 4.5


def _start(model: str, params: dict[str, Any], count: int = 1, graph: Any = None, seed: int = 0) -> SteppedState:
    spec = models.get(model)
    compiled = E12.compile(spec, NoGraph() if graph is None else graph, spec.resolve_params(params))
    state = E12.initialise(compiled, InitSpec(mode="random", count=count), seed)
    assert isinstance(state, SteppedState)
    return state


def _advance(state: SteppedState, steps: int = 1) -> str:
    return str(E12.advance(state, StopSpec(max_steps=state.step + steps)))


def _binomial_ok(successes: float, trials: int, prob: float) -> bool:
    return abs(successes - trials * prob) <= Z * math.sqrt(trials * prob * (1.0 - prob)) + 1e-9


# ======================================================== information cascade
def _forced_cascade(p: float, value: int, signals: str, coins: list[float]) -> SteppedState:
    """A run with the given true value, signals ('H'/'L') and tie-breaking draws."""
    state = _start("PM-052", {"p": p}, count=len(signals))
    d = state.data
    d["value"] = value
    d["high"] = np.array([s == "H" for s in signals])
    d["coin"] = np.asarray(coins, np.float64)
    _advance(state, len(signals))
    return state


def test_cascade_first_individuals_by_hand() -> None:
    """Sec. II.A, worked for p = 0.7.

    Signals H, H: both adopt.  The third then adopts even after L: seen from
    outside, the second adopted either on H, or on L by the toss of a coin, so
    the odds for V = 1 are [p/(1-p)] * [(p + (1-p)/2) / ((1-p) + p/2)]
    = (7/3)(0.85/0.65) = 3.051; one L divides them by 7/3, leaving 1.31 > 1.
    Everyone after that adopts and the belief of the public stays at
    3.051/4.051 = 0.7532.
    """
    p = 0.7
    s = _forced_cascade(p, 1, "HHLLLL", [0.9] * 6)
    assert s.data["action"].tolist() == [1, 1, 1, 1, 1, 1]
    assert s.data["followed"].tolist() == [0, 0, 1, 1, 1, 1]
    odds = (p / (1 - p)) * ((p + (1 - p) / 2) / ((1 - p) + p / 2))
    sc = E12.scalars(s)
    assert sc["public_belief"] == pytest.approx(odds / (1 + odds), abs=1e-12)
    assert sc["cascade"] == 1 and sc["first_follower"] == 3 and sc["correct_cascade"] == 1
    # H then L: the second is indifferent (one H against one L) and tosses a coin
    adopts = _forced_cascade(p, 1, "HLL", [0.9, 0.49, 0.9])
    assert adopts.data["action"].tolist() == [1, 1, 1] and adopts.data["followed"].tolist() == [0, 0, 1]
    rejects = _forced_cascade(p, 1, "HLHL", [0.9, 0.51, 0.9, 0.2])
    # the rejection reveals the L: the public is back at 1/2 and the third follows its signal;
    # the fourth, with L after an adoption, is indifferent again and its coin (0.2) says adopt
    assert rejects.data["action"].tolist() == [1, 0, 1, 1]
    assert rejects.data["followed"].tolist() == [0, 0, 0, 0]
    assert np.asarray(rejects.rows)[2, 1] == pytest.approx(0.5, abs=1e-12)
    # L, L starts a DOWN cascade, wrong when the value is 1
    down = _forced_cascade(p, 1, "LLHH", [0.1] * 4)
    assert down.data["action"].tolist() == [0, 0, 0, 0]
    sc = E12.scalars(down)
    assert sc["cascade"] == -1 and sc["wrong_cascade"] == 1 and sc["first_follower"] == 3


def _counting_rule(high: np.ndarray, coin: np.ndarray) -> list[int]:
    """The outcome as the source describes it in words (Sec. II.A and footnote
    23): only the difference d between adoptions and rejections matters.  At
    d = 0 the individual follows its signal; at d = +1 it adopts on H and
    tosses a coin on L (mirror image at -1); once d reaches +2 or -2 everyone
    adopts or rejects."""
    d, locked, out = 0, 0, []
    for h, u in zip(high, coin, strict=True):
        if locked:
            a = locked == 1
        elif d == 0:
            a = bool(h)
        elif d == 1:
            a = True if h else bool(u < 0.5)
        else:
            a = bool(u < 0.5) if h else False
        out.append(int(a))
        if not locked:
            d += 1 if a else -1
            if abs(d) == 2:
                locked = d // 2
    return out


def test_cascade_matches_the_counting_rule_of_the_source() -> None:
    """The engine applies Bayes' rule to probabilities; the source states the
    resulting behaviour as a rule on the difference between adoptions and
    rejections.  Same signals and coins, 400 queues of 40, three accuracies."""
    for p in (0.55, 0.75, 0.97):
        for seed in range(400):
            s = _start("PM-052", {"p": p}, count=40, seed=seed)
            _advance(s, 40)
            d = s.data
            assert d["action"].tolist() == _counting_rule(d["high"], d["coin"]), (p, seed)


@pytest.mark.parametrize("p", [0.6, 0.9])
def test_cascade_probabilities_of_eq_1_and_eq_3(p: float) -> None:
    """Eq. (1): UP, none, DOWN after n individuals; Eq. (3): the same given the
    value (correct, none, wrong).  20,000 queues for each n; binomial errors."""
    runs = 20_000
    for n in (2, 4, 10):
        e = ensemble("PM-052", initial=n, n=runs, seed=100 + n, p=p)
        up, none, down = analytic.cascade_probabilities(p, n)
        assert _binomial_ok(e.scalars["up_cascade"].sum(), runs, up)
        assert _binomial_ok(e.scalars["no_cascade"].sum(), runs, none)
        assert _binomial_ok(e.scalars["down_cascade"].sum(), runs, down)
        right, none3, wrong = analytic.cascade_probabilities_given_value(p, n)
        assert none3 == pytest.approx(none) and right + none3 + wrong == pytest.approx(1.0)
        assert _binomial_ok(e.scalars["correct_cascade"].sum(), runs, right)
        assert _binomial_ok(e.scalars["wrong_cascade"].sum(), runs, wrong)
        # given V = 1 the correct cascade is UP
        high = e.scalars["true_value"] == 1
        assert _binomial_ok(e.scalars["up_cascade"][high].sum(), int(high.sum()), right)
        assert _binomial_ok(high.sum(), runs, 0.5)


def test_cascade_numbers_printed_in_the_source() -> None:
    """After two individuals (Eqs. 1-2): (1 - p + p²)/2, p - p², (1 - p + p²)/2
    and, given V = 1, p(p+1)/2, p(1-p), (p-2)(p-1)/2.  'Even for a very noisy
    signal ... this probability [of no cascade] after only 10 individuals is
    less than 0.1 percent'.  'If p = .75, the probability of ending up in the
    correct cascade [is] .81' (Sec. III.A.3)."""
    for p in (0.55, 0.7, 0.95):
        up, none, down = analytic.cascade_probabilities(p, 2)
        assert up == pytest.approx((1 - p + p * p) / 2) and none == pytest.approx(p - p * p) and down == up
        right, _, wrong = analytic.cascade_probabilities_given_value(p, 2)
        assert right == pytest.approx(p * (p + 1) / 2) and wrong == pytest.approx((p - 2) * (p - 1) / 2)
    assert 0.0009 < analytic.cascade_probabilities(0.5 + 1e-9, 10)[1] < 0.001
    assert round(analytic.cascade_probabilities_given_value(0.75, 1000)[0], 2) == 0.81
    runs = 20_000
    e = ensemble("PM-052", initial=60, n=runs, seed=7, p=0.75)
    assert _binomial_ok(e.scalars["correct_cascade"].sum(), runs, 0.75 * 1.75 / (2 * 0.8125))


def test_cascade_refuses() -> None:
    for bad in (0.5, 1.0):
        with pytest.raises(ValueError, match="strictly between"):
            simulate("PM-052", initial=5, p=bad)


# ============================================================= civil violence
def _cv_tiny(positions: dict[int, tuple[int, int]], n_agents: int, size: int = 7) -> dict[str, Any]:
    n = len(positions)
    grid = np.full((size, size), -1, np.int64)
    x, y = np.zeros(n, np.int64), np.zeros(n, np.int64)
    for who, (px, py) in positions.items():
        grid[px, py] = who
        x[who], y[who] = px, py
    return {"grid": grid, "x": x, "y": y, "status": np.zeros(n_agents, np.int64),
            "release": np.zeros(n_agents, np.float64), "c": np.zeros(1, np.int64),
            "rng": xrng.seed_state(np.uint64(5)), "size": size, "n_agents": n_agents}


def _cv_run(t: dict[str, Any], period: int, order: list[int], grievance: list[float], risk: list[float],
            vision: float = 1.0, threshold: float = 0.1, k: float = 2.3, max_jail: float = 10.0,
            move: bool = False) -> None:
    _cv_period(period, np.asarray(order, np.int64), t["n_agents"], t["size"], t["grid"], t["x"], t["y"],
               t["status"], t["release"], np.asarray(grievance), np.asarray(risk), vision_offsets(vision),
               vision_offsets(vision), threshold, k, max_jail, move, t["rng"], t["c"])


def test_civil_violence_few_agents_by_hand() -> None:
    """Agents 0, 1, 2 and a cop (3) in a row at (3,2), (3,3), (3,4), (3,5); nobody moves; vision 1.

    Agent 2 sees the cop and no active: P = 1 - exp(-2.3) = 0.8997 ('P = 0.9
    when C = 1 and A = 1').  With grievance 0.5 and risk aversion 0.5 its net
    risk is 0.4499 and G - N = 0.0501 <= T = 0.1: quiet.  Agent 0 sees no cop:
    net risk 0, active with grievance 0.2.  Agent 1 sees no cop: active.
    With agent 1 active before it decides, agent 2 has C/A = 1/2,
    P = 1 - exp(-1.15) = 0.6834, N = 0.3417, G - N = 0.158 > 0.1: active.
    The cop then sees one active (agent 2) and jails it.
    """
    assert analytic.civil_violence_arrest_probability(1, 1) == pytest.approx(0.8997, abs=5e-5)
    assert round(analytic.civil_violence_arrest_probability(1, 1), 1) == 0.9
    assert analytic.civil_violence_arrest_probability(1, 2) == pytest.approx(0.6834, abs=5e-5)
    where = {0: (3, 2), 1: (3, 3), 2: (3, 4), 3: (3, 5)}
    grievance, risk = [0.2, 0.2, 0.5], [0.9, 0.9, 0.5]
    t = _cv_tiny(where, 3)
    _cv_run(t, 0, [2, 0, 1], grievance, risk)  # agent 2 decides first, alone with the cop
    assert t["status"].tolist() == [ACTIVE, ACTIVE, QUIET]
    _cv_run(t, 1, [2, 3, 0, 1], grievance, risk)  # now agent 1 is active next to it
    assert t["status"].tolist() == [ACTIVE, ACTIVE, JAILED] and t["c"][0] == 1
    assert 1.0 <= t["release"][2] < 11.0  # a term from U(0, 10) starting in period 1
    term = t["release"][2] - 1.0
    # jailed: not counted, does nothing, keeps its site; free again in the first period after the term
    for period in range(2, 14):
        _cv_run(t, period, [2, 0, 1], grievance, risk)
        assert (t["status"][2] == JAILED) == (period < 1.0 + term), period
    assert t["grid"][3, 4] == 2 and t["status"][2] == ACTIVE  # out again, next to an active: active


def test_civil_violence_vision_and_movement() -> None:
    """Vision v: the v nearest sites to the north, south, east and west.  A
    move goes to an empty one of them, each equally likely."""
    assert sorted(map(tuple, vision_offsets(1.7).tolist())) == [(-1, 0), (0, -1), (0, 1), (1, 0)]
    assert len(vision_offsets(7)) == 28 and all(0 in o for o in vision_offsets(7).tolist())
    counts = np.zeros((7, 7), np.int64)
    for _ in range(4000):
        t = _cv_tiny({0: (3, 3), 1: (3, 4)}, 2)  # the eastern neighbour is taken
        t["rng"] = xrng.seed_state(np.uint64(_))
        _cv_run(t, 0, [0], [0.0, 0.0], [0.0, 0.0], vision=2.0, move=True)
        counts[t["x"][0], t["y"][0]] += 1
        assert t["grid"][3, 3] == -1 and t["grid"][t["x"][0], t["y"][0]] == 0
    reached = {(3, 1), (3, 2), (3, 5), (1, 3), (2, 3), (4, 3), (5, 3)}
    assert {(int(a), int(b)) for a, b in zip(*np.nonzero(counts), strict=True)} == reached
    for site in reached:
        assert _binomial_ok(counts[site], 4000, 1 / 7)


def _cv_reference(d: dict[str, Any], p: dict[str, Any], periods: int, orders: list[np.ndarray]) -> dict[str, Any]:
    """Model I written with dictionaries and sets, fed the same random numbers."""
    size, n_agents = d["size"], d["n_agents"]
    where = {who: (int(d["x"][who]), int(d["y"][who])) for who in range(n_agents + d["n_cops"])}
    occupant = {site: who for who, site in where.items()}
    status = dict.fromkeys(range(n_agents), "quiet")
    free_at: dict[int, float] = {}
    rng = d["kernel_rng"].copy()
    arms = {"agent": math.floor(float(p["vision"])), "cop": math.floor(float(p["cop_vision"]))}

    def sees(who: int, kind: str) -> list[tuple[int, int]]:
        px, py = where[who]
        return [((px + sx * r) % size, (py + sy * r) % size)
                for r in range(1, arms[kind] + 1) for sx, sy in ((0, 1), (0, -1), (1, 0), (-1, 0))]

    def move(who: int, kind: str) -> None:
        empty = [s for s in sees(who, kind) if s not in occupant]
        if empty:
            target = empty[xrng.randint.py_func(rng, len(empty))]
            del occupant[where[who]]
            occupant[target] = who
            where[who] = target

    for period in range(periods):
        for who in [w for w, t in free_at.items() if t <= period]:
            status[who] = "quiet"
            del free_at[who]
        for who in orders[period].tolist():
            if who < n_agents:
                if status[who] == "jailed":
                    continue
                if p["movement"] != "none":
                    move(who, "agent")
                others = [occupant[s] for s in sees(who, "agent") if s in occupant]
                cops = sum(o >= n_agents for o in others)
                actives = 1 + sum(o < n_agents and status[o] == "active" for o in others)
                grievance = d["hardship"][who] * (1.0 - float(p["L"]))
                risk = d["risk_aversion"][who] * (1.0 - math.exp(-float(p["k"]) * cops / actives))
                status[who] = "active" if grievance - risk > float(p["T"]) else "quiet"
            else:
                if p["movement"] != "none":
                    move(who, "cop")
                rebels = [occupant[s] for s in sees(who, "cop")
                          if s in occupant and occupant[s] < n_agents and status[occupant[s]] == "active"]
                if rebels:
                    caught = rebels[xrng.randint.py_func(rng, len(rebels))]
                    status[caught] = "jailed"
                    free_at[caught] = period + float(p["J_max"]) * xrng.uniform.py_func(rng)
    return {"where": where, "status": status}


@pytest.mark.parametrize("params", [
    {"size": 12, "L": 0.6, "vision": 3, "cop_vision": 2, "J_max": 4, "cop_density": 0.06},
    {"size": 10, "L": 0.3, "vision": 1.7, "cop_vision": 1.7, "J_max": 2, "cop_density": 0.1,
     "population_density": 0.85},
    {"size": 9, "L": 0.5, "vision": 2, "cop_vision": 4, "J_max": 6, "cop_density": 0.08, "movement": "none"},
])
def test_civil_violence_matches_independent_implementation(params: dict[str, Any]) -> None:
    for seed in range(3):
        state = _start("PM-238", params, seed=seed)
        p = state.compiled.params
        start = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in state.data.items()}
        orders = []
        twin = np.random.Generator(np.random.PCG64(seed))
        twin.bit_generator.state = state.data["rng"].bit_generator.state
        periods = 25
        for _ in range(periods):
            orders.append(twin.permutation(start["n_agents"] + start["n_cops"]))
        _advance(state, periods)
        ref = _cv_reference(start, p, periods, orders)
        d = state.data
        names = {QUIET: "quiet", ACTIVE: "active", JAILED: "jailed"}
        assert [names[int(s)] for s in d["status"]] == [ref["status"][i] for i in range(d["n_agents"])]
        assert [(int(a), int(b)) for a, b in zip(d["x"], d["y"], strict=True)] == \
            [ref["where"][i] for i in range(d["x"].size)]
        assert d["c"][0] > 0  # arrests happened, so jail was exercised
        # one occupant per site, everybody on the lattice
        assert np.count_nonzero(d["grid"] >= 0) == d["x"].size
        assert np.array_equal(d["grid"][d["x"], d["y"]], np.arange(d["x"].size))


def test_civil_violence_without_cops_is_exact() -> None:
    """Without cops the arrest probability is 0, so after the first period an
    agent is active exactly when H(1 - L) > T, for good.  The number of actives
    is binomial with probability 1 - T/(1 - L) (H is uniform on (0,1))."""
    for legitimacy, threshold in ((0.82, 0.1), (0.5, 0.2), (0.95, 0.1)):
        share = analytic.civil_violence_active_share_without_cops(legitimacy, threshold)
        assert share == pytest.approx(max(0.0, 1 - threshold / (1 - legitimacy)))
        r = simulate("PM-238", L=legitimacy, T=threshold, cop_density=0.0, max_steps=6, seed=3)
        active = r.node["grievance"] > threshold
        assert np.array_equal(r.node["state"] == ACTIVE, active)
        assert np.all(r.series["active agents"][1:] == active.sum()) and r.scalars["arrests"] == 0
        assert r.scalars["n_agents"] == 1120 and r.scalars["n_cops"] == 0
        runs = 60
        e = ensemble("PM-238", L=legitimacy, T=threshold, cop_density=0.0, size=20, max_steps=2, n=runs, seed=9)
        assert _binomial_ok(e.scalars["actives"].sum(), runs * 280, share)
    assert analytic.civil_violence_active_share_without_cops(0.82, 0.1) == pytest.approx(0.4444, abs=1e-4)


def test_civil_violence_cops_deter_and_jail() -> None:
    """Qualitative statements of the source that hold here: with cops there are
    fewer actives than without ('deterrence'), arrests fill the jail, and
    numbers add up.  Run 2 inputs (the defaults)."""
    r = simulate("PM-238", max_steps=400, seed=2)
    a, j, q = (r.series[k] for k in ("active agents", "jailed agents", "quiet agents"))
    assert np.all(a + j + q == 1120) and r.scalars["n_cops"] == 64
    free = analytic.civil_violence_active_share_without_cops(0.82, 0.1) * 1120
    assert a[50:].max() < 0.5 * free and j[50:].min() > 0 and r.scalars["arrests"] > 0
    assert r.stop_reason == "step-limit"


def test_civil_violence_refuses() -> None:
    with pytest.raises(ValueError, match="at most 1"):
        simulate("PM-238", population_density=0.99, cop_density=0.04, max_steps=1)
    with pytest.raises(ValueError, match="half the lattice"):
        simulate("PM-238", size=10, max_steps=1)
    with pytest.raises(ValueError, match="whole number"):
        simulate("PM-238", size=20.5, max_steps=1)


# =========================================================== meme competition
def _meme_reference(graph: StaticGraph, p: dict[str, Any], seed_state: np.ndarray, units: int
                    ) -> list[tuple[int, int, int]]:
    """The model with one explicit screen and one memory list per agent, fed
    the same random numbers.  Returns the posts (selection, author, meme)."""
    n = graph.n_nodes
    window = math.floor(float(p["t_w"]) * n)
    rng = seed_state.copy()
    followers = [graph.indices[graph.indptr[i]:graph.indptr[i + 1]].tolist() for i in range(n)]
    follows = [graph.in_indices[graph.in_indptr[i]:graph.in_indptr[i + 1]].tolist() for i in range(n)]
    # screen[i][j]: posts received from j, newest first, as (time, meme); memory[i]: own posts, newest first
    screen: list[dict[int, list[tuple[int, int]]]] = [{j: [] for j in follows[i]} for i in range(n)]
    memory: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    posts: list[tuple[int, int, int]] = []
    memes = 0

    def post(now: int, who: int, meme: int) -> None:
        posts.append((now, who, meme))
        memory[who].insert(0, (now, meme))
        for f in followers[who]:
            screen[f][who].insert(0, (now, meme))

    for now in range(1, units * n + 1):
        for i in range(n):  # forget: a post stays for `window` selections after its own
            memory[i] = [x for x in memory[i] if now - x[0] <= window]
            for j in screen[i]:
                screen[i][j] = [x for x in screen[i][j] if now - x[0] <= window]
        i = xrng.randint.py_func(rng, n)
        if xrng.uniform.py_func(rng) < float(p["p_n"]):
            post(now, i, memes)
            memes += 1
            continue
        for j in follows[i]:
            for when, meme in list(screen[i][j]):
                if when == now:
                    continue  # only possible if an agent follows itself
                if xrng.uniform.py_func(rng) < float(p["p_r"]):
                    if xrng.uniform.py_func(rng) < float(p["p_m"]):
                        if memory[i]:
                            post(now, i, memory[i][xrng.randint.py_func(rng, len(memory[i]))][1])
                    else:
                        post(now, i, meme)
    return posts


@pytest.mark.parametrize(("directed", "params"), [
    (True, {"p_n": 0.3, "p_r": 0.3, "p_m": 0.4, "t_w": 1.0}),
    (False, {"p_n": 0.3, "p_r": 0.3, "p_m": 0.5, "t_w": 1.5}),
    (True, {"p_n": 0.4, "p_r": 0.2, "p_m": 0.0, "t_w": 2.3}),
])
def test_meme_matches_independent_implementation(directed: bool, params: dict[str, Any]) -> None:
    graph = directed_random(25, 3.0, seed=4) if directed else erdos_renyi(25, 3.0, seed=4)
    n, units = graph.n_nodes, 12
    state = _start("PM-104", params, graph=graph, seed=11)
    ref = _meme_reference(graph, state.compiled.params, state.data["kernel_rng"], units)
    _advance(state, units)
    d = state.data
    assert d["dropped"] == 0  # the whole log is still there
    used = int(d["c"][0])
    got = list(zip(d["post_time"][:used].tolist(), d["post_author"][:used].tolist(),
                   d["post_meme"][:used].tolist(), strict=True))
    assert got == ref and len(ref) > 150
    reposts = sum(1 for k, (_, _, m) in enumerate(ref) if any(m == q[2] for q in ref[:k]))
    assert reposts > 30
    # the run's statistics against the list of posts
    sc = E12.scalars(state)
    assert sc["posts"] == len(ref) and sc["memes"] == len({m for _, _, m in ref})
    by_author = np.bincount([a for _, a, _ in ref], minlength=n)
    assert np.array_equal(E12.node(state)["posts"], by_author)
    per_unit = np.bincount([(t - 1) // n for t, _, _ in ref], minlength=units) / n
    assert np.allclose(np.asarray(state.rows)[1:, 0], per_unit)
    lifetimes = []
    for meme in range(sc["memes"]):
        present = sorted({(t - 1) // n for t, _, m in ref if m == meme})
        best = run = 1
        for a, b in pairwise(present):
            run = run + 1 if b == a + 1 else 1
            best = max(best, run)
        lifetimes.append(best)
    assert sc["longest_meme_lifetime"] == max(lifetimes)
    assert sc["mean_meme_lifetime"] == pytest.approx(float(np.mean(lifetimes)))


def test_meme_log_is_trimmed_without_changing_the_run() -> None:
    """Old posts are dropped from the log during a long run; the statistics
    must be those of the full list of posts (second implementation)."""
    graph = directed_random(40, 3.0, seed=2)
    params = {"p_n": 0.3, "p_r": 0.3, "p_m": 0.3, "t_w": 0.5}
    state = _start("PM-104", params, graph=graph, seed=5)
    state.data.update({k: state.data[k][:64].copy() for k in ("post_meme", "post_time", "post_prev", "post_author")})
    ref = _meme_reference(graph, state.compiled.params, state.data["kernel_rng"], 30)
    _advance(state, 30)
    assert state.data["dropped"] > 300 and state.data["post_meme"].size < len(ref)
    sc = E12.scalars(state)
    assert sc["posts"] == len(ref) and sc["memes"] == len({m for _, _, m in ref})
    assert np.array_equal(E12.node(state)["posts"], np.bincount([a for _, a, _ in ref], minlength=40))


def _meme_log(graph: StaticGraph, p_n: float, p_r: float, p_m: float, window: int, selections: int,
              seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    room = 40 * selections
    meme, when, prev, author = (np.empty(room, np.int64) for _ in range(4))
    last, c = np.full(graph.n_nodes, -1, np.int64), np.zeros(3, np.int64)
    done = _meme_selections(1, selections, graph.in_indptr, graph.in_indices, p_n, p_r, p_m, window,
                            meme, when, prev, author, last, xrng.seed_state(np.uint64(seed)), c)
    assert done == selections and c[2] == 0
    return when[:c[0]], author[:c[0]], meme[:c[0]]


def test_meme_rule_by_hand() -> None:
    """Agent 1 follows agent 0 (link 0 -> 1); agent 0 follows nobody.

    p_n = 1: every selection is one post about a meme never seen before.
    p_n = 0 from an empty start: nothing is ever posted.
    Memory only (p_m = 1): a meme never leaves its author.  Reposting only
    (p_m = 0, p_r = 1): whenever agent 1 is selected and reads, it reposts
    everything agent 0 posted in the last `window` selections, newest first.
    """
    pair = StaticGraph.from_edges(2, [0], [1], directed=True)
    when, author, meme = _meme_log(pair, 1.0, 0.5, 0.5, 4, 50, 1)
    assert when.tolist() == list(range(1, 51)) and meme.tolist() == list(range(50))
    assert _meme_log(pair, 0.0, 1.0, 0.5, 4, 50, 1)[0].size == 0
    window = 3
    when, author, meme = _meme_log(pair, 0.5, 1.0, 0.0, window, 400, 3)
    posts = list(zip(when.tolist(), author.tolist(), meme.tolist(), strict=True))
    own = [(t, m) for t, a, m in posts if a == 0]
    first_seen: dict[int, int] = {}
    for t, _, m in posts:
        first_seen.setdefault(m, t)
    reads = 0
    for now in range(1, 401):
        mine = [m for t, a, m in posts if a == 1 and t == now]
        if not mine or (len(mine) == 1 and first_seen[mine[0]] == now):
            continue  # nothing posted, or one new meme
        assert mine == [m for t, m in reversed(own) if 1 <= now - t <= window], now
        reads += 1
    assert reads > 20
    graph = directed_random(60, 4.0, seed=1)
    for p_m, spreads in ((1.0, False), (0.0, True)):
        _, author, meme = _meme_log(graph, 0.3, 0.2, p_m, 60, 3000, 2)
        authors_per_meme = [len(set(author[meme == m].tolist())) for m in range(int(meme.max()) + 1)]
        assert (max(authors_per_meme) > 1) == spreads
        assert meme.size > np.unique(meme).size  # memes are posted again either way


def test_meme_without_attention_is_binomial() -> None:
    """p_r = 0: nobody reposts.  Every post is a new meme, posted once, alive
    for one time unit, and the number of posts is binomial(N * units, p_n)."""
    graph = erdos_renyi(500, 6.0, seed=1)
    r = simulate("PM-104", graph, p_r=0.0, max_steps=40, seed=3)
    sc = r.scalars
    assert sc["posts"] == sc["memes"] and sc["share_of_memes_posted_once"] == 1.0
    assert sc["longest_meme_lifetime"] == 1 and sc["largest_meme_posts"] == 1
    assert _binomial_ok(sc["posts"], 500 * 40, 0.45)
    assert np.all(r.series["share of posts about new memes"][1:] == 1.0)


def test_meme_posting_rates_without_memory() -> None:
    """Without memory (p_m = 0) the expected posts of each agent per time unit
    solve a = p_n + (1 - p_n) p_r (W/N) A a exactly (linearity of expectation;
    `analytic.meme_posting_rates`).  Directed random network, 300 agents,
    reposts per post 0.6.  The mean over agents is compared with the standard
    error of 40 block means of 100 time units; the agents' own rates must
    follow the predicted ones."""
    graph = directed_random(300, 6.0, seed=8)
    p_n, t_w = 0.45, 1.0
    p_r = 0.6 / analytic.meme_reposts_per_post(graph, p_n, 1.0, t_w)
    assert analytic.meme_reposts_per_post(graph, p_n, p_r, t_w) == pytest.approx(0.6)
    rates = analytic.meme_posting_rates(graph, p_n, p_r, t_w)
    assert rates.min() >= p_n - 1e-12  # nobody posts less than its own new memes
    assert rates.mean() > 2 * p_n
    r = simulate("PM-104", graph, p_n=p_n, p_r=p_r, p_m=0.0, t_w=t_w, max_steps=4100, seed=6)
    blocks = r.series["posts per agent"][101:].reshape(40, 100).mean(axis=1)
    assert abs(blocks.mean() - rates.mean()) <= Z * blocks.std(ddof=1) / math.sqrt(40)
    assert blocks.std(ddof=1) / math.sqrt(40) < 0.02 * rates.mean()  # the comparison is sharp
    measured = r.node["posts"] / 4100
    assert np.corrcoef(measured, rates)[0, 1] > 0.98
    # with memory, a call on an empty memory posts nothing: fewer posts, never more
    with_memory = simulate("PM-104", graph, p_n=p_n, p_r=p_r, p_m=0.4, t_w=t_w, max_steps=1100, seed=6)
    assert with_memory.series["posts per agent"][101:].mean() < blocks.mean() - Z * blocks.std(ddof=1)


def test_meme_runaway_stops_at_the_size_limit() -> None:
    """When every post causes more than one further post there is no steady
    state; the run ends with 'size-limit' instead of filling the memory."""
    graph = erdos_renyi(200, 20.0, seed=1)
    assert analytic.meme_reposts_per_post(graph, 0.45, 0.5) > 1.0
    with pytest.raises(ValueError, match="no steady state"):
        analytic.meme_posting_rates(graph, 0.45, 0.5)
    r = simulate("PM-104", graph, p_r=0.5, p_m=0.0, max_steps=200, seed=1)
    assert r.stop_reason == "size-limit" and r.scalars["time_units"] < 200


def test_meme_refuses() -> None:
    graph = erdos_renyi(50, 4.0, seed=1)
    with pytest.raises(ValueError, match="shorter than one agent selection"):
        simulate("PM-104", graph, t_w=0.001, max_steps=1)
    with pytest.raises(ValueError, match="not verified on none"):
        simulate("PM-104", max_steps=1)
