"""Verification of distributed asynchronous shortest paths (PM-300).

Source: Bertsekas, 'Distributed Dynamic Programming', IEEE Trans. Automatic
Control AC-27 (1982), Example 1 and Secs. III-IV.  The source has no
simulations and prints no numbers, so the checks are rounds and single
events worked by hand, and its statements: the estimates end at the shortest
distances for any order of events and from both extreme starts (Propositions
1 and 2; the distances by Dijkstra's algorithm of another library and by
listing all paths), what k synchronous rounds give from each start (proof of
Proposition 2; by listing all paths and walks), the two-sided bound of Eq.
21 with the monotonicity of Eq. 28, the dependence of the number of rounds
on the link lengths from the lower start (remark after Proposition 2, with
the closed form for a three-node example worked out below), and that the
minimising neighbours give shortest routes (Proposition 3).
"""

from __future__ import annotations

from itertools import product
from math import ceil, inf

import networkx as nx
import numpy as np
import pytest

import unde
import unde.analytic as an
from unde.engines.e3_distance import initial_state, round_order, run_events
from unde.substrates.static import StaticGraph

MODEL = "PM-300"

# four nodes; lengths: 0-1: 4, 0-2: 1, 1-2: 2, 1-3: 5, 2-3: 9.  Shortest distances to node 0: 0, 3, 1, 8.
SMALL = ([0, 0, 1, 1, 2], [1, 2, 2, 3, 3], [4.0, 1.0, 2.0, 5.0, 9.0])


def _small() -> StaticGraph:
    return StaticGraph.from_edges(4, *SMALL)


def _random_graph(seed: int, n: int = 30, m: int = 70, directed: bool = False) -> StaticGraph:
    """A weighted graph in which every node has a route to node 0: a random
    tree towards node 0 plus random extra links; lengths uniform on (0.5, 3)."""
    rng = np.random.default_rng(seed)
    src = list(range(1, n)) + list(rng.integers(0, n, m))
    dst = [int(rng.integers(0, i)) for i in range(1, n)] + list(rng.integers(0, n, m))
    return StaticGraph.from_edges(n, src, dst, rng.uniform(0.5, 3.0, len(src)), directed=directed)


def _nx(graph: StaticGraph) -> nx.DiGraph:
    a = graph.to_scipy().tocoo()
    g = nx.DiGraph()
    g.add_nodes_from(range(graph.n_nodes))
    g.add_weighted_edges_from(zip(a.row.tolist(), a.col.tolist(), a.data.tolist(), strict=True))
    return g


def _estimates(graph: StaticGraph, rounds: int, **params: str | int) -> np.ndarray:
    r = unde.simulate(MODEL, graph, params, seed=11, max_steps=rounds)
    assert r.scalars["rounds"] <= rounds
    return np.asarray(r.node["estimate"])


def test_three_rounds_by_hand() -> None:
    g = _small()
    # from infinity.  Round 1: node 1 hears 0 from node 0: 4; node 2: 1; node 3 hears only infinity.
    assert np.array_equal(_estimates(g, 1), [0.0, 4.0, 1.0, inf])
    # round 2: node 1: min(4 + 0, 2 + 1, 5 + inf) = 3; node 2: min(1, 2 + 4, 9 + inf) = 1; node 3: min(5 + 4, 9 + 1) = 9
    assert np.array_equal(_estimates(g, 2), [0.0, 3.0, 1.0, 9.0])
    # round 3: node 3: min(5 + 3, 9 + 1) = 8
    assert np.array_equal(_estimates(g, 3), [0.0, 3.0, 1.0, 8.0])
    r = unde.simulate(MODEL, g, seed=1)
    # the fourth round changes nothing and delivers the final values: the run ends
    assert r.stop_reason == "absorbed" and r.scalars["rounds"] == 4 and r.scalars["rounds_to_correct"] == 3
    assert np.array_equal(r.node["estimate"], [0.0, 3.0, 1.0, 8.0])
    assert np.array_equal(r.node["next_hop"], [-1, 2, 0, 1])
    assert np.array_equal(r.series["nodes with the correct distance"], [1, 2, 3, 4, 4])
    assert np.array_equal(r.series["nodes with an estimate too high"], [3, 2, 1, 0, 0])
    assert np.array_equal(r.series["nodes with an estimate too low"], [0, 0, 0, 0, 0])
    assert np.array_equal(r.series["estimates changed in the round"], [0, 2, 2, 1, 0])
    assert r.scalars["estimate_changes"] == 5 and r.scalars["largest_distance"] == 8.0
    assert r.scalars["computations"] == 16 and r.scalars["transmissions"] == 40
    # from zero.  Round 1: node 1: min(4, 2, 5) = 2; node 2: min(1, 2, 9) = 1; node 3: min(5, 9) = 5
    assert np.array_equal(_estimates(g, 1, start="zero"), [0.0, 2.0, 1.0, 5.0])
    # round 2: node 1: min(4, 2 + 1, 5 + 5) = 3; node 2: min(1, 2 + 2, 9 + 5) = 1; node 3: min(5 + 2, 9 + 1) = 7
    assert np.array_equal(_estimates(g, 2, start="zero"), [0.0, 3.0, 1.0, 7.0])
    # round 3: node 3: min(5 + 3, 9 + 1) = 8
    assert np.array_equal(_estimates(g, 3, start="zero"), [0.0, 3.0, 1.0, 8.0])
    z = unde.simulate(MODEL, g, {"start": "zero"}, seed=1)
    assert z.stop_reason == "absorbed" and z.scalars["rounds"] == 4 and z.scalars["rounds_to_correct"] == 3
    assert np.array_equal(z.series["nodes with an estimate too low"], [3, 2, 1, 0, 0])
    assert np.array_equal(z.series["nodes with an estimate too high"], [0, 0, 0, 0, 0])


def test_events_by_hand_in_a_chosen_order() -> None:
    """Single computations and transmissions on the chain 0 - 1 - 2 with
    lengths 1 and 1, started at infinity (Eqs. 12 and 14)."""
    g = StaticGraph.from_edges(3, [0, 1], [1, 2])
    indptr, heads = g.indptr.astype(np.int64), g.indices.astype(np.int64)
    lengths = np.ones(4)
    # links in storage order: 0->1, 1->0, 1->2, 2->1; buffer k is the tail's copy of the head's estimate
    assert heads.tolist() == [1, 0, 2, 1]
    own, buf = initial_state("infinite", 3, heads, 0)
    assert own.tolist() == [0.0, inf, inf] and buf.tolist() == [inf, 0.0, inf, inf]

    def do(event: int) -> int:
        return int(run_events(np.array([event], np.int64), indptr, heads, lengths, 0, own, buf))

    n = 3
    assert do(2) == 0 and own.tolist() == [0.0, inf, inf]       # node 2 computes: 1 + inf
    assert do(1) == 1 and own.tolist() == [0.0, 1.0, inf]       # node 1 computes: min(1 + 0, 1 + inf) = 1
    assert do(2) == 0 and own.tolist() == [0.0, 1.0, inf]       # node 2 has not heard of it yet
    assert do(n + 3) == 0 and buf.tolist() == [inf, 0.0, inf, 1.0]   # node 1 transmits to node 2
    assert do(2) == 1 and own.tolist() == [0.0, 1.0, 2.0]       # node 2 computes: 1 + 1
    assert do(0) == 0 and own.tolist() == [0.0, 1.0, 2.0]       # the destination stays at 0
    assert do(n + 0) == 0 and do(n + 2) == 0 and buf.tolist() == [1.0, 0.0, 2.0, 1.0]
    assert do(1) == 0 and do(2) == 0 and do(0) == 0
    # the zero start: node 2 computes with a buffer that says 0 and gets 1; after hearing 1 it gets 2
    own, buf = initial_state("zero", 3, heads, 0)
    assert own.tolist() == [0.0, 0.0, 0.0] and buf.tolist() == [0.0] * 4
    assert do(2) == 1 and do(1) == 1 and own.tolist() == [0.0, 1.0, 1.0]
    assert do(n + 3) == 0 and do(2) == 1 and own.tolist() == [0.0, 1.0, 2.0]
    # a round holds every event once
    assert round_order("synchronous", 3, 4, None).tolist() == [3, 4, 5, 6, 0, 1, 2]
    assert sorted(round_order("random", 3, 4, np.random.default_rng(1)).tolist()) == list(range(7))


@pytest.mark.parametrize(("order", "start"), [("synchronous", "infinite"), ("synchronous", "zero"),
                                             ("random", "infinite"), ("random", "zero")],
                         ids=["synchronous-infinite", "synchronous-zero", "random-infinite", "random-zero"])
def test_final_estimates_are_the_shortest_distances(order: str, start: str) -> None:
    """Propositions 1 and 2: finite-time convergence to d* for any timing and
    both extreme starts; d* by Dijkstra's algorithm in networkx."""
    for seed, directed, destination in [(1, False, 0), (2, True, 0), (3, False, 17), (4, True, 0)]:
        g = _random_graph(seed, directed=directed)
        if directed and destination != 0:
            continue
        r = unde.simulate(MODEL, g, {"order": order, "start": start, "destination": destination}, seed=seed)
        want = nx.single_source_dijkstra_path_length(_nx(g).reverse(), destination)
        exact = np.array([want[i] for i in range(g.n_nodes)])
        assert r.stop_reason == "absorbed" and r.scalars["converged"] == 1
        assert np.allclose(r.node["estimate"], exact, rtol=1e-13, atol=0.0)
        assert r.scalars["nodes_correct"] == g.n_nodes == r.scalars["nodes_reachable"]
        assert 0 <= r.scalars["rounds_to_correct"] <= r.scalars["rounds"]
        assert np.allclose(an.shortest_distances_to(g, destination), exact, rtol=1e-13, atol=0.0)
        if order == "synchronous" and start == "infinite":
            # proof of Proposition 2: T^k(upper start) = d* for k >= n (in fact n - 1)
            assert r.scalars["rounds_to_correct"] == an.bellman_ford_rounds(g, destination) <= g.n_nodes - 1
            assert r.scalars["rounds"] == r.scalars["rounds_to_correct"] + 1
    # by listing every path of the four-node example: the same distances
    small = _nx(_small())
    by_listing = [0.0] + [min(nx.path_weight(small, p, "weight") for p in nx.all_simple_paths(small, i, 0))
                          for i in (1, 2, 3)]
    assert by_listing == [0.0, 3.0, 1.0, 8.0]
    r = unde.simulate(MODEL, _small(), {"order": order, "start": start}, seed=5)
    assert np.array_equal(r.node["estimate"], by_listing)


def test_round_k_from_infinity_is_the_shortest_path_of_at_most_k_links() -> None:
    """T^k of the upper start, by listing all paths with at most k links."""
    g = _random_graph(7, n=8, m=9)
    h = _nx(g)
    for k in range(1, 8):
        want = [0.0]
        for i in range(1, 8):
            lengths = [nx.path_weight(h, p, "weight") for p in nx.all_simple_paths(h, i, 0, cutoff=k)]
            want.append(min(lengths) if lengths else inf)
        got = _estimates(g, k)
        assert np.allclose(got, want, rtol=1e-13, atol=0.0), k
        assert np.array_equal(got, an.bellman_ford_iterate(g, 0, k))
    assert np.array_equal(_estimates(g, 7), _estimates(g, 50))


def test_round_k_from_zero_is_the_shortest_walk_of_k_links() -> None:
    """T^k of the lower start: the shortest walk that takes k links, or ends
    at the destination earlier ('the length of a path starting from i with k
    links', proof of Proposition 2), by listing all sequences of nodes."""
    g = _random_graph(8, n=5, m=3)
    a = g.to_scipy().toarray()
    for k in range(1, 6):
        want = np.full(5, inf)
        want[0] = 0.0
        for start in range(1, 5):
            for walk in product(range(5), repeat=k):
                at, total = start, 0.0
                for nxt in walk:
                    if a[at, nxt] == 0.0:
                        total = inf
                        break
                    total += a[at, nxt]
                    at = nxt
                    if at == 0:
                        break
                want[start] = min(want[start], total)
        got = _estimates(g, k, start="zero")
        assert np.allclose(got, want, rtol=1e-13, atol=0.0), k
        assert np.array_equal(got, an.bellman_ford_iterate(g, 0, k, "zero"))


def test_estimates_stay_between_the_two_extreme_runs() -> None:
    """Eq. 21 with Eqs. 24-28: with the same timing, the run from the lower
    start never exceeds the run from the upper start, the true distances lie
    between them, the upper run never rises and the lower run never falls."""
    for seed, directed in [(21, False), (22, True)]:
        g = _random_graph(seed, n=25, m=40, directed=directed)
        exact = an.shortest_distances_to(g, 0)
        low_before, high_before = np.zeros(25), np.full(25, inf)
        met = False
        for k in range(1, 40):
            low = np.asarray(unde.simulate(MODEL, g, {"order": "random", "start": "zero"}, seed=seed,
                                           max_steps=k).node["estimate"])
            high = np.asarray(unde.simulate(MODEL, g, {"order": "random", "start": "infinite"}, seed=seed,
                                            max_steps=k).node["estimate"])
            slack = 1e-12
            assert np.all(low <= exact + slack) and np.all(exact <= high + slack)
            assert np.all(low >= low_before) and np.all(high <= high_before)
            low_before, high_before = low, high
            met = met or bool(np.allclose(low, high, rtol=1e-12, atol=0.0))
        assert met
        # the timing is the same in both runs: the random order depends on the seed only
        a = unde.simulate(MODEL, g, {"order": "random"}, seed=seed)
        b = unde.simulate(MODEL, g, {"order": "random"}, seed=seed)
        assert np.array_equal(a.node["estimate"], b.node["estimate"]) and a.scalars == b.scalars


@pytest.mark.parametrize(("far", "near"), [(10.0, 1.0), (10.0, 0.5), (3.0, 1.0), (100.0, 0.25)])
def test_rounds_from_zero_depend_on_the_link_lengths(far: float, near: float) -> None:
    """'the number of iterations needed for finite convergence of T^k(J)
    depends on the link lengths' (after Proposition 2).  Chain 0 - 1 - 2 with
    lengths ``far`` (0-1) and ``near`` (1-2), synchronous.  From zero, by
    induction: node 1 has min(far, k near) and node 2 has
    min(far + near, k near) after round k, so the estimates are correct from
    round ceil(far / near) + 1 on.  From infinity two rounds do, whatever
    the lengths."""
    g = StaticGraph.from_edges(3, [0, 1], [1, 2], [far, near])
    need = ceil(far / near) + 1
    for k in (1, 2, need // 2, need - 1, need, need + 3):
        assert np.array_equal(_estimates(g, k, start="zero"),
                              [0.0, min(far, k * near), min(far + near, k * near)]), k
    r = unde.simulate(MODEL, g, {"start": "zero"}, seed=1)
    assert r.stop_reason == "absorbed" and r.scalars["rounds_to_correct"] == need
    assert r.scalars["rounds"] == need + 1
    top = unde.simulate(MODEL, g, seed=1)
    assert top.scalars["rounds_to_correct"] == 2 and top.scalars["rounds"] == 3
    assert np.array_equal(top.node["estimate"], r.node["estimate"])


def test_next_hops_form_shortest_paths() -> None:
    """Proposition 3: after finitely many steps the minimising choice at
    every node is optimal; following it leads to the destination along a
    route of the shortest length."""
    for seed, directed, order in [(31, False, "random"), (32, True, "random"), (33, True, "synchronous")]:
        g = _random_graph(seed, directed=directed)
        a = g.to_scipy().toarray()
        r = unde.simulate(MODEL, g, {"order": order, "start": "zero"}, seed=seed)
        exact = an.shortest_distances_to(g, 0)
        hop = np.asarray(r.node["next_hop"])
        assert hop[0] == -1
        for i in range(1, g.n_nodes):
            at, total, links = i, 0.0, 0
            while at != 0:
                assert a[at, hop[at]] > 0.0 and links < g.n_nodes
                total += a[at, hop[at]]
                at, links = int(hop[at]), links + 1
            assert abs(total - exact[i]) <= 1e-12 * exact[i]


def test_nodes_without_a_path_and_refusals() -> None:
    # nodes 0-1-2 in a chain; nodes 3 and 4 linked to each other only (length 2); node 5 alone
    g = StaticGraph.from_edges(6, [0, 1, 3], [1, 2, 4], [1.0, 1.0, 2.0])
    up = unde.simulate(MODEL, g, seed=1)
    assert up.stop_reason == "absorbed" and up.scalars["nodes_reachable"] == 3
    assert np.array_equal(up.node["estimate"], [0.0, 1.0, 2.0, inf, inf, inf])
    assert np.array_equal(up.node["estimate"], up.node["distance"]) and up.scalars["nodes_correct"] == 6
    assert np.array_equal(up.node["next_hop"], [-1, 0, 1, -1, -1, -1])
    # from zero the two nodes that only reach each other count upwards by their link length for ever;
    # the node without links computes the smallest of nothing, which is infinite
    down = unde.simulate(MODEL, g, {"start": "zero"}, seed=1, max_steps=50)
    assert down.stop_reason == "step-limit" and down.scalars["converged"] == 0
    assert np.array_equal(down.node["estimate"], [0.0, 1.0, 2.0, 100.0, 100.0, inf])
    assert down.scalars["nodes_correct"] == 4 and down.scalars["rounds_to_correct"] == -1
    # a directed link is one-way: 1 -> 0 lets node 1 reach node 0, not the reverse
    one_way = StaticGraph.from_edges(3, [1, 0], [0, 2], [2.0, 5.0], directed=True)
    r = unde.simulate(MODEL, one_way, seed=1)
    assert np.array_equal(r.node["estimate"], [0.0, 2.0, inf])
    r = unde.simulate(MODEL, one_way, {"destination": 2}, seed=1)
    assert np.array_equal(r.node["estimate"], [5.0, 7.0, 0.0])
    # a single node is its own destination
    alone = unde.simulate(MODEL, StaticGraph.from_edges(1, [], []), seed=1)
    assert alone.stop_reason == "absorbed" and alone.scalars["rounds"] == 0
    with pytest.raises(ValueError, match="only the nodes 0 to 5"):
        unde.simulate(MODEL, g, {"destination": 6})
    with pytest.raises(ValueError, match="number of a node"):
        unde.simulate(MODEL, g, {"destination": 1.5})
    with pytest.raises(ValueError, match="positive"):
        unde.simulate(MODEL, StaticGraph.from_edges(3, [0, 1], [1, 2], [1.0, -2.0]))
    with pytest.raises(ValueError):
        unde.simulate(MODEL, g, {"order": "backwards"})
    with pytest.raises(ValueError):
        unde.simulate(MODEL, g, {"start": "one"})
    with pytest.raises(ValueError):
        an.bellman_ford_iterate(g, 0, 1, "one")
