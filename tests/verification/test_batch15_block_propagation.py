"""Verification of blockchain block propagation (PM-295).

Source: Decker, Wattenhofer, 'Information Propagation in the Bitcoin
Network', IEEE P2P 2013.  The source is a measurement study with a model in
one formula (Eq. 2): the chance of a fork is 1 - (1 - P_b)^U, U the time
integral of the share of nodes that have not received a block.  Checks: a
scripted run worked by hand; the arrival times of a single block; the chance
that the first height of a run forks, which is exact on any network; the
numbers of Eq. 3; Eq. 2 against a long run; and a second implementation of
the relay rules.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path

import unde
import unde.analytic as an
from unde.engines import engine_for
from unde.run.config import InitSpec, StopSpec
from unde.substrates.static import StaticGraph

MODEL = "PM-295"


def _engine(graph: StaticGraph, interval: float, delay: float) -> tuple[Any, Any]:
    spec = unde.models.get(MODEL)
    engine = engine_for("E1", spec.rule)
    return engine, engine.compile(spec, graph, spec.resolve_params({"block_interval": interval,
                                                                    "relay_delay": delay}))


class _Script:
    """Stands in for the random generator: scripted gaps between blocks and finders."""

    def __init__(self, gaps: list[float], finders: list[int]) -> None:
        self.gaps, self.finders = list(gaps), list(finders)

    def exponential(self, mean: float) -> float:
        return self.gaps.pop(0)

    def integers(self, low: int, high: int) -> int:
        return self.finders.pop(0)


def test_two_nodes_by_hand() -> None:
    """Two linked nodes, delay 1.  Node 0 finds block 1 at t = 10; node 1, which
    has not received it, finds block 2 at t = 10.5 (a fork at height 1) and
    block 3 on top of it at t = 12.  Block 1 reaches node 1 at 11 and block 2
    reaches node 0 at 11.5: both ignored, same height.  Block 3 reaches node 0
    at 13 and node 0 switches."""
    engine, compiled = _engine(unde.graphs.path(2), 600.0, 1.0)
    state = engine.initialise(compiled, InitSpec(), 0)
    state.data["next_find"] = 10.0
    state.data["rng"] = _Script([0.5, 1.5, 1000.0], [0, 1, 1])
    assert engine.advance(state, StopSpec(max_steps=3)) == "step-limit"
    assert state.time == 12.0 and state.times == [0.0, 10.0, 10.5, 12.0]
    # just before block 3 is found: node 0 on block 1, node 1 on block 2
    assert list(state.data["head"]) == [1, 2] and state.rows[-1] == [1.0, 2.0, 1.0, 1.0]
    assert engine.advance(state, StopSpec(max_steps=4, max_time=500.0)) == "step-limit"
    assert state.time == 500.0 and engine.advance(state, StopSpec(max_time=500.0)) == "time-limit"
    d = state.data
    assert d["parent"] == [-1, 0, 0, 2] and d["height"] == [0, 1, 1, 2] and d["finder"] == [-1, 0, 1, 1]
    assert list(d["head"]) == [3, 3] and list(d["adopted"]) == [13.0, 12.0]
    s = engine.scalars(state)
    assert s["blocks_found"] == 3 and s["chain_height"] == 2 and s["blocks_off_chain"] == 1
    assert s["forked_heights"] == 1 and s["fork_rate"] == 0.5 and s["heads_at_end"] == 1
    # height 1: node 1 was without a block of that height for 0.5; height 2: node 0 for 1
    assert s["mean_uninformed_time"] == (0.5 / 2 + 1.0 / 2) / 2
    assert abs(s["predicted_fork_rate"] - (1 - (1 - 1 / 600) ** 0.375)) < 1e-15


def _distances(graph: StaticGraph) -> np.ndarray:
    return np.asarray(shortest_path(sp.csr_array(graph.to_scipy()), unweighted=True, directed=False))


def test_a_single_block_arrives_after_distance_times_delay() -> None:
    g = unde.graphs.watts_strogatz(40, 4, 0.1, seed=4)
    engine, compiled = _engine(g, 1e6, 1.5)
    state = engine.initialise(compiled, InitSpec(), 3)
    engine.advance(state, StopSpec(max_steps=2))
    d = state.data
    assert len(d["parent"]) == 2 and np.all(d["head"] == 1)     # one block, held by everybody
    origin, found = d["finder"][1], d["found"][1]
    assert np.allclose(d["adopted"] - found, 1.5 * _distances(g)[origin], atol=1e-6)
    waited = engine.scalars(state)["mean_uninformed_time"]
    assert abs(waited - an.block_uninformed_time(g, 1.5)[origin]) < 1e-6
    assert abs(waited - 1.5 * _distances(g)[origin].mean()) < 1e-6


GRAPHS = {
    "complete": (lambda: unde.graphs.complete(6), 3.0, 1.0),
    "path": (lambda: unde.graphs.path(7), 8.0, 1.0),
    "star": (lambda: unde.graphs.star(8), 10.0, 2.0),
    "random-regular": (lambda: unde.graphs.random_regular(20, 3, seed=6), 12.0, 1.0),
}


def _first_height_forks(graph: StaticGraph, interval: float, delay: float, runs: int) -> float:
    """Share of runs in which a second block is found at height 1."""
    engine, compiled = _engine(graph, interval, delay)
    forks = 0
    for seed in range(runs):
        state = engine.initialise(compiled, InitSpec(), seed)
        steps = 0
        while state.data["complete"] < 1:            # until height 1 has reached every node
            steps += 1
            engine.advance(state, StopSpec(max_steps=steps))
        forks += state.data["blocks_at"][1] >= 2
    return forks / runs


@pytest.mark.parametrize("name", list(GRAPHS))
def test_first_height_fork_chance_is_exact(name: str) -> None:
    """All nodes start on the same block.  The first block is found by a
    uniform node o and reaches node j after delay x distance(o, j); until then
    j finds a competing block at rate 1 / (n x interval).  So the chance of a
    fork at height 1 is the mean over o of 1 - exp(-delay x sum_j distance(o, j) / (n x interval))."""
    build, interval, delay = GRAPHS[name]
    g = build()
    n = g.n_nodes
    exact = float(np.mean(1 - np.exp(-delay * _distances(g).sum(axis=1) / (n * interval))))
    assert abs(an.block_first_fork_probability(g, delay, interval) - exact) < 1e-14
    if name == "complete":
        assert abs(exact - (1 - np.exp(-delay * (n - 1) / (n * interval)))) < 1e-15
    assert 0.15 < exact < 0.45                       # the settings give the comparison power
    runs = 6000
    share = _first_height_forks(g, interval, delay, runs)
    assert abs(share - exact) < 4 * np.sqrt(exact * (1 - exact) / runs)


def test_equation_3_of_the_source() -> None:
    """Eq. 3: 1 - (1 - 1/633.68)^11.37 = 1.78%, the source's prediction for the
    Bitcoin network; and a run with those two numbers."""
    assert round(100 * an.block_fork_probability(633.68, 11.37), 2) == 1.78
    # the observed rate, 169 forks in 10000 blocks, is overestimated 'by only 5%'
    assert round(100 * (an.block_fork_probability(633.68, 11.37) / 0.0169 - 1)) == 5
    # a complete network of 4 whose blocks need 11.37 s on average to reach a node
    g = unde.graphs.complete(4)
    delay = 11.37 * 4 / 3
    assert np.allclose(an.block_uninformed_time(g, delay), 11.37)
    exact = an.block_first_fork_probability(g, delay, 633.68)
    assert round(100 * exact, 2) == 1.78
    runs = 30000
    share = _first_height_forks(g, 633.68, delay, runs)
    assert abs(share - exact) < 4 * np.sqrt(exact * (1 - exact) / runs)


def _long_run() -> tuple[Any, Any, StaticGraph]:
    g = unde.graphs.random_regular(30, 3, seed=8)
    engine, compiled = _engine(g, 600.0, 3.0)
    state = engine.initialise(compiled, InitSpec(), 12)
    assert engine.advance(state, StopSpec(max_steps=15000)) == "step-limit"
    return engine, state, g


def test_fork_rate_of_a_long_run_matches_equation_2() -> None:
    """The source's central claim: the delay with which blocks spread accounts
    for the forks.  Fork rate of 15000 blocks against Eq. 2 with the uninformed
    time of the network (the formula neglects terms of relative size U / interval,
    here 1.5%, far below the sampling error)."""
    engine, state, g = _long_run()
    s = engine.scalars(state)
    waited = an.block_uninformed_time(g, 3.0)
    predicted = float(np.mean([an.block_fork_probability(600.0, u) for u in waited]))
    heights = s["chain_height"]
    assert heights > 14000 and 0.01 < predicted < 0.02
    assert abs(s["fork_rate"] - predicted) < 4 * np.sqrt(predicted * (1 - predicted) / heights)
    # the run's own uninformed time and the prediction made from it
    assert abs(s["mean_uninformed_time"] - waited.mean()) < 0.02 * waited.mean()
    assert abs(s["predicted_fork_rate"] - predicted) < 0.02 * predicted


def test_block_accounting_of_a_long_run() -> None:
    engine, state, _ = _long_run()
    d, s = state.data, engine.scalars(state)
    height = np.asarray(d["height"])
    parent = np.asarray(d["parent"])
    assert np.all(height[1:] == height[parent[1:]] + 1)
    assert np.all(np.diff(d["found"]) >= 0)
    counts = np.bincount(height)
    assert np.all(counts >= 1) and counts.size - 1 == s["chain_height"]
    assert s["blocks_found"] == len(parent) - 1 == s["chain_height"] + s["blocks_off_chain"]
    assert s["forked_heights"] == int((counts >= 2).sum()) <= s["blocks_off_chain"]
    # every node's head is at the top of the chain or one below (a block is still spreading)
    assert height[d["head"]].min() >= s["chain_height"] - 1
    series = np.asarray(state.rows)
    assert np.all(np.diff(series[:, 0]) >= 0) and np.all(np.diff(series[:, 3]) >= 0)
    assert np.all(series[:, 1] >= 1) and np.all(series[:, 2] <= 29)


def _replay(graph: StaticGraph, delay: float, finds: list[tuple[float, int]], end: float) -> tuple[list[int], list[int]]:
    """The relay rules written a second time, without an event queue: at every
    find, first deliver (in time order, then order of sending) everything that
    arrives before it.  Returns the parent of every block and the final heads."""
    a = sp.csr_array(graph.to_scipy())
    neighbours = [list(a.indices[a.indptr[i]:a.indptr[i + 1]]) for i in range(graph.n_nodes)]
    parent, height = [-1], [0]
    head = [0] * graph.n_nodes
    travelling: list[tuple[float, int, int, int]] = []
    sent = 0

    def take(node: int, block: int, t: float) -> None:
        nonlocal sent
        head[node] = block
        for j in neighbours[node]:
            sent += 1
            travelling.append((t + delay, sent, int(j), block))

    def deliver(until: float) -> None:
        while True:
            due = [m for m in travelling if m[0] <= until]
            if not due:
                return
            first = min(due)
            travelling.remove(first)
            t, _, node, block = first
            if height[block] > height[head[node]]:
                take(node, block, t)

    for t, finder in finds:
        deliver(t)
        parent.append(head[finder])
        height.append(height[head[finder]] + 1)
        take(finder, len(parent) - 1, t)
    deliver(end)
    return parent, head


def test_matches_an_independent_implementation() -> None:
    """Same finders and times, relay rules implemented twice: same chain.  With
    delay 2 and a block every 5 on a ring of 12, forks are frequent."""
    g = unde.graphs.ring(12)
    engine, compiled = _engine(g, 5.0, 2.0)
    for seed in range(5):
        state = engine.initialise(compiled, InitSpec(), seed)
        engine.advance(state, StopSpec(max_steps=150))
        d = state.data
        finds = list(zip(d["found"][1:], d["finder"][1:], strict=True))
        parent, head = _replay(g, 2.0, finds, state.time)
        assert parent == d["parent"] and head == list(d["head"])
        assert engine.scalars(state)["forked_heights"] > 10


def test_time_limit_and_refusals() -> None:
    g = unde.graphs.random_regular(30, 3, seed=1)
    r = unde.simulate(MODEL, g, seed=5, max_time=60000.0)
    assert r.stop_reason == "time-limit" and r.t[-1] == 60000.0
    assert 60 < r.scalars["blocks_found"] < 150             # about one block per 600
    again = unde.simulate(MODEL, g, seed=5, max_time=60000.0)
    assert again.scalars == r.scalars and np.array_equal(again.node["head_block"], r.node["head_block"])
    assert np.array_equal(r.node["head_height"], np.full(30, r.scalars["chain_height"])) or r.scalars["heads_at_end"] > 1
    with pytest.raises(ValueError, match="greater than 1"):
        unde.simulate(MODEL, g, {"block_interval": 1.0}, seed=1, max_time=10.0)
    with pytest.raises(ValueError, match="greater than 0"):
        unde.simulate(MODEL, g, {"relay_delay": 0.0}, seed=1, max_time=10.0)
    with pytest.raises(ValueError, match="undirected"):
        unde.simulate(MODEL, StaticGraph.from_edges(3, [0, 1, 2], [1, 2, 0], directed=True), seed=1,
                      max_time=10.0)
