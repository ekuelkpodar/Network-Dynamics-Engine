"""Verification of the Crucitti-Latora-Marchiori efficiency cascade (PM-125) on engine E7.

Source: Crucitti, Latora, Marchiori, Phys. Rev. E 69, 045104(R) (2004),
arXiv:cond-mat/0309141v2.  Equation and figure numbers are the source's.
"""

from __future__ import annotations

import heapq
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest

from unde import ensemble, simulate
from unde.engines import efficiency as ef
from unde.substrates import barabasi_albert, erdos_renyi, ring, star
from unde.substrates.static import StaticGraph


def _edges(g: StaticGraph) -> list[tuple[int, int]]:
    rows = np.repeat(np.arange(g.n_nodes), np.diff(g.indptr))
    return [(int(u), int(v)) for u, v in zip(rows, g.indices, strict=True) if u < v]


@pytest.mark.parametrize("weighted", [False, True])
def test_load_and_efficiency_match_networkx(weighted: bool) -> None:
    """The path kernel against NetworkX on a graph with several components, with
    all nodes present and with a fifth switched off.  Load: NetworkX's weighted
    betweenness (which splits a pair's unit over its equally short paths),
    counted for ordered pairs, plus 2 (c - 1) per node when end nodes count, c
    being the size of its component.  Efficiency: the sum of 1 / distance over
    ordered pairs.  Arc lengths are 1 (many ties) or drawn from {1, 2, 4}, sums
    of which are exact in floating point, so ties are the same for both codes."""
    g = erdos_renyi(250, 2.6, seed=3)
    rng = np.random.default_rng(1)
    edges = _edges(g)
    by_edge = {e: (float(rng.choice([1.0, 2.0, 4.0])) if weighted else 1.0) for e in edges}
    rows = np.repeat(np.arange(g.n_nodes), np.diff(g.indptr))
    length = np.array([by_edge[(min(u, v), max(u, v))] for u, v in zip(rows.tolist(), g.indices.tolist(),
                                                                         strict=True)])
    for alive in (np.ones(g.n_nodes, np.bool_), rng.random(g.n_nodes) < 0.8):
        graph = nx.Graph()
        graph.add_nodes_from(np.flatnonzero(alive).tolist())
        graph.add_weighted_edges_from([(u, v, w) for (u, v), w in by_edge.items() if alive[u] and alive[v]],
                                      weight="length")
        bet = nx.betweenness_centrality(graph, normalized=False, weight="length")
        expected = np.zeros(g.n_nodes)
        for node, value in bet.items():
            expected[node] = 2.0 * value
        total = 0.0
        size = np.zeros(g.n_nodes)
        for source, dist in nx.all_pairs_dijkstra_path_length(graph, weight="length"):
            total += sum(1.0 / d for target, d in dist.items() if target != source)
            size[source] = len(dist)
        load, got_total = ef.efficient_path_load(g.indptr, g.indices, length, alive, False)
        assert np.allclose(load, expected, rtol=1e-10, atol=1e-9)
        assert got_total == pytest.approx(total, rel=1e-12)
        load, got_total = ef.efficient_path_load(g.indptr, g.indices, length, alive, True)
        assert np.allclose(load, expected + np.where(alive, 2.0 * (size - 1.0), 0.0), rtol=1e-10, atol=1e-9)
        assert got_total == pytest.approx(total, rel=1e-12)


def test_cascade_worked_by_hand() -> None:
    """A ring of 5 nodes, end nodes not counted.

    Intact: every node lies on the one path between its two neighbours, load 2
    (ordered pairs); each node has 2 nodes at distance 1 and 2 at distance 2, so
    Eq. 1 gives E = 5 (2 + 2/2) / 20 = 3/4.

    Remove node 0.  The path 1-2-3-4 remains; nodes 2 and 3 each carry two pairs,
    load 4; E = 2 (3 + 2/2 + 1/3) / 20 = 13/30 (N stays 5 in Eq. 1).

    * alpha = 2: capacity 4 is not exceeded, nothing is congested, E stays 13/30.
    * alpha = 1: capacity 2, so nodes 2 and 3 work at 2/4.  Links 1-2 and 3-4 get
      efficiency 1/2 and link 2-3, between two congested nodes, 1/4: lengths
      2, 4, 2.  A path has no other routes, so loads do not change and this is
      the resting state: E = 2 (1/2 + 1/4 + 1/2 + 1/6 + 1/6 + 1/8) / 20 = 41/240.
    * alpha = 3/2: factor 3/4, efficiencies 3/4, 9/16, 3/4.
    """
    g = ring(5)
    r = simulate("PM-125", g, alpha=2.0, initial=[0])
    assert np.allclose(r.node["initial_load"], 2.0)
    assert r.scalars["efficiency_initial"] == pytest.approx(3 / 4)
    assert r.series["efficiency"].tolist() == pytest.approx([3 / 4, 13 / 30])
    assert r.scalars["efficiency"] == pytest.approx(13 / 30)
    assert r.scalars["n_congested"] == 0 and r.scalars["period"] == 1 and r.stop_reason == "absorbed"
    assert list(r.node["final_state"]) == [0, 2, 2, 2, 2]

    r = simulate("PM-125", g, alpha=1.0, initial=[0])
    assert r.node["final_load"].tolist() == pytest.approx([0, 0, 4, 4, 0])
    assert r.series["efficiency"].tolist() == pytest.approx([3 / 4, 13 / 30, 41 / 240])
    assert r.scalars["efficiency"] == pytest.approx(41 / 240)
    assert r.scalars["relative_efficiency"] == pytest.approx(41 / 180)
    assert r.scalars["n_congested"] == 2 and r.scalars["period"] == 1
    assert list(r.node["final_state"]) == [0, 2, 1, 1, 2]

    r = simulate("PM-125", g, alpha=1.5, initial=[0])
    a, b = 4 / 3, 16 / 9  # lengths of the outer links and of the middle link
    expected = 2 * (2 / a + 1 / b + 2 / (a + b) + 1 / (2 * a + b)) / 20
    assert r.scalars["efficiency"] == pytest.approx(expected)

    # with end nodes counted every node also carries its own 2 (c - 1) paths:
    # initial load 2 + 8, after the removal 4 + 6 for nodes 2 and 3; 10 is not above capacity 10
    r = simulate("PM-125", g, alpha=1.0, endpoints="counted", initial=[0])
    assert np.allclose(r.node["initial_load"], 10.0) and r.scalars["n_congested"] == 0
    assert r.node["final_load"].tolist() == pytest.approx([0, 6, 10, 10, 6])

    # a star without its hub is a set of isolated nodes: no paths, efficiency 0
    r = simulate("PM-125", star(6), alpha=1.0, removal="load-based")
    assert r.node["final_state"][0] == 0 and r.scalars["efficiency"] == 0.0
    assert r.scalars["efficiency_initial"] == pytest.approx((2 * 5 * 1.0 + 5 * 4 * 0.5) / 30)


def _exact_paths(adj: dict[int, dict[int, Fraction]], endpoints: bool) -> tuple[dict[int, Fraction], Fraction]:
    """Load of every node and the summed efficiency of all ordered pairs, in exact
    rational arithmetic.  ``adj[u][v]`` is the efficiency of the link u-v (links
    of efficiency 0 are left out)."""
    load = dict.fromkeys(adj, Fraction(0))
    total = Fraction(0)
    for s in adj:
        dist: dict[int, Fraction] = {s: Fraction(0)}
        sigma = {s: 1}
        preds: dict[int, list[int]] = {s: []}
        order: list[int] = []
        done: set[int] = set()
        heap: list[tuple[Fraction, int]] = [(Fraction(0), s)]
        while heap:
            d, u = heapq.heappop(heap)
            if u in done:
                continue
            done.add(u)
            order.append(u)
            for v, e in adj[u].items():
                if v in done:
                    continue
                nd = d + 1 / e
                if v not in dist or nd < dist[v]:
                    dist[v], sigma[v], preds[v] = nd, sigma[u], [u]
                    heapq.heappush(heap, (nd, v))
                elif nd == dist[v]:
                    sigma[v] += sigma[u]
                    preds[v].append(u)
        delta = dict.fromkeys(order, Fraction(0))
        for w in reversed(order[1:]):
            total += 1 / dist[w]
            for v in preds[w]:
                delta[v] += Fraction(sigma[v], sigma[w]) * (1 + delta[w])
            load[w] += delta[w] + (1 if endpoints else 0)
        if endpoints:
            load[s] += len(order) - 1
    return load, total


def _exact_cascade(g: StaticGraph, alpha: Fraction, trigger: int, endpoints: bool, max_steps: int = 200,
                   ) -> tuple[list[Fraction], int, set[int]]:
    """Independent implementation of the model in exact arithmetic.  Returns the
    efficiency after every step, the step at which the repeating cycle starts and
    the nodes congested at the last step."""
    n = g.n_nodes
    full: dict[int, dict[int, Fraction]] = {u: {} for u in range(n)}
    for u, v in _edges(g):
        full[u][v] = full[v][u] = Fraction(1)
    load0, total = _exact_paths(full, endpoints)
    capacity = {u: alpha * load0[u] for u in range(n)}
    series = [total / (n * (n - 1))]
    alive = [u for u in range(n) if u != trigger]
    factor = dict.fromkeys(alive, Fraction(1))
    seen: dict[tuple[Fraction, ...], int] = {tuple(factor[u] for u in alive): 0}
    for step in range(1, max_steps + 1):
        adj = {u: {v: factor[u] * factor[v] for v in full[u] if v != trigger and factor[u] * factor[v] > 0}
               for u in alive}
        load, total = _exact_paths(adj, endpoints)
        series.append(total / (n * (n - 1)))
        over = {u for u in alive if load[u] > capacity[u]}
        factor = {u: (capacity[u] / load[u] if u in over else Fraction(1)) for u in alive}
        key = tuple(factor[u] for u in alive)
        if key in seen:
            return series, seen[key] + 1, over
        seen[key] = step
    raise AssertionError("no repetition found")


@pytest.mark.parametrize(("name", "alpha", "endpoints"), [
    ("ba", "101/100", False), ("ba", "11/10", False), ("ba", "3/2", False), ("ba", "101/100", True),
    ("er", "1", False), ("er", "21/20", False), ("er", "21/20", True),
])
def test_matches_independent_reference_implementation(name: str, alpha: str, endpoints: bool) -> None:
    """The whole cascade against an independent implementation in exact rational
    arithmetic (its own path search, no tolerances): the efficiency after every
    step, the cycle the run ends in, and which nodes are congested, on a
    scale-free and a random graph, for a hub and for an ordinary node."""
    g = barabasi_albert(45, 2, seed=4) if name == "ba" else erdos_renyi(45, 3.5, seed=6)
    a = Fraction(alpha)
    hub = int(np.argmax(g.out_degree))
    for trigger in (hub, 17 if hub != 17 else 5):
        series, cycle_start, over = _exact_cascade(g, a, trigger, endpoints)
        r = simulate("PM-125", g, alpha=float(a), endpoints="counted" if endpoints else "not-counted",
                     initial=[trigger])
        assert r.stop_reason == "absorbed"
        assert np.allclose(r.series["efficiency"], [float(x) for x in series], rtol=1e-9, atol=0.0)
        window = [float(x) for x in series[cycle_start:]]
        assert r.scalars["period"] == len(window)
        assert r.scalars["efficiency"] == pytest.approx(float(np.mean(window)), rel=1e-9)
        assert r.scalars["efficiency_low"] == pytest.approx(min(window), rel=1e-9)
        assert r.scalars["efficiency_high"] == pytest.approx(max(window), rel=1e-9)
        assert set(np.flatnonzero(r.node["final_state"] == 1).tolist()) == over


def test_high_tolerance_leaves_the_network_unaffected() -> None:
    """Text on Fig. 1: at alpha = 1.3 'the efficiency of the network is completely
    unaffected by the failure of the node' (random removals, scale-free network).
    Here: for 20 random removals on a scale-free network of 500 nodes no node is
    ever congested, and the efficiency is that of the network without the
    removed node, computed with NetworkX (Eq. 1, N unchanged)."""
    g = barabasi_albert(500, 5, seed=1)
    n = g.n_nodes
    graph = nx.Graph(_edges(g))
    for k in range(20):
        r = simulate("PM-125", g, alpha=1.3, seed=7, realisation=k)
        (removed,) = np.flatnonzero(r.node["final_state"] == 0).tolist()
        rest = graph.subgraph([u for u in graph if u != removed])
        expected = nx.global_efficiency(rest) * (n - 1) * (n - 2) / (n * (n - 1))
        assert r.scalars["n_congested"] == 0 and r.scalars["period"] == 1
        assert r.scalars["efficiency"] == pytest.approx(expected, rel=1e-9)
        assert r.scalars["relative_efficiency"] > 0.99
    e = ensemble("PM-125", g, alpha=1.3, n=20, seed=7)
    assert np.all(e.scalars["n_congested"] == 0)


def test_scale_free_network_figures() -> None:
    """The paper's scale-free network: Barabasi-Albert, N = 2000, K = 10000 (here
    9985 links), Figs. 1 and 2b, read from the figures to about 0.01.

    * Efficiency of the intact network: about 0.33 in the figures.
    * Removal of the node with the largest load, alpha below alpha_c: efficiency
      about 0.2 (0.20 at alpha = 1.05, 0.21 at 1.2); the text on Fig. 1 says the
      collapsed network 'has lost the 40% of the initial efficiency'.
    * The collapsed state does not come to rest (the zigzag of Fig. 1).
    * alpha = 1.5: no collapse for either kind of removal (Fig. 2b: 0.32 to 0.33).

    Tolerances: 0.015 on the efficiencies, for the reading error of the figures
    and the difference between two networks grown by the same procedure.

    Not asserted: the critical tolerances.  The paper gives alpha_c = 1.3 +- 0.05
    for load-based removal and says the value varies between realisations; on
    this network the collapse ends between 1.2 and 1.25.
    """
    g = barabasi_albert(2000, 5, seed=1)
    assert g.n_edges == 9985
    low = simulate("PM-125", g, alpha=1.05, removal="load-based")
    assert low.scalars["efficiency_initial"] == pytest.approx(0.33, abs=0.015)
    assert low.scalars["efficiency"] == pytest.approx(0.20, abs=0.015)
    assert low.scalars["relative_efficiency"] == pytest.approx(0.60, abs=0.04)
    assert low.scalars["period"] >= 2 and low.stop_reason == "absorbed"
    mid = simulate("PM-125", g, alpha=1.2, removal="load-based")
    assert mid.scalars["efficiency"] == pytest.approx(0.21, abs=0.015)
    assert mid.scalars["efficiency"] > low.scalars["efficiency"]
    for removal in ("load-based", "random"):
        high = simulate("PM-125", g, alpha=1.5, removal=removal, seed=2)
        assert high.scalars["relative_efficiency"] > 0.98
