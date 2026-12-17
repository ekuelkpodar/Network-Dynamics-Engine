"""Verification of PM-555, Gafni and Bertsekas' link reversal algorithms
(IEEE Trans. Commun. 29(1), 11-18, 1981)."""

from __future__ import annotations

import igraph as ig
import numpy as np

from unde import simulate
from unde.models.catalogue import SPECS
from unde.substrates import StaticGraph

M = next(s for s in SPECS if s.id == "PM-555")


def _graph(n: int, edges: list[tuple[int, int]]) -> StaticGraph:
    e = np.asarray(edges, np.int64)
    return StaticGraph.from_edges(n, e[:, 0], e[:, 1])


def _connected_er(n: int, m: int, seed: int) -> list[tuple[int, int]]:
    """A random spanning tree (each node joins a random earlier one, labels
    shuffled) plus random links up to m links in all."""
    rng = np.random.default_rng(seed)
    label = rng.permutation(n)
    pairs = {(int(min(label[i], label[j])), int(max(label[i], label[j])))
             for i in range(1, n) for j in [int(rng.integers(i))]}
    while len(pairs) < m:
        a, b = (int(x) for x in rng.integers(0, n, 2))
        if a != b:
            pairs.add((min(a, b), max(a, b)))
    edges = sorted(pairs)
    rng.shuffle(edges)
    return edges


def _directions(r: object, n: int, dest: int) -> set[tuple[int, int]]:
    node, ev = r.node, r.events  # type: ignore[attr-defined]
    key = [(int(node["a"][i]), int(node["b"][i]), i) for i in range(n)]
    out = set()
    for u, v in zip(ev["link_u"].tolist(), ev["link_v"].tolist(), strict=True):
        if v == dest or (u != dest and key[v] < key[u]):
            out.add((u, v))
        else:
            out.add((v, u))
    return out


def test_reversal_ends_destination_oriented_and_acyclic() -> None:
    """Claims 1 and 2: on a connected network the process stops after
    finitely many iterations at a destination-oriented ADG, and every
    intermediate graph is acyclic (links go from higher to lower number)."""
    for method in ("", "partial-"):
        for start in ("random-start", None):
            variant = (method + start) if start else (method.rstrip("-") or None)
            for seed in range(5):
                edges = _connected_er(60, 110, seed)
                r = simulate(M, _graph(60, edges), {"destination": seed, "failures": 8}, seed=seed,
                             variant=variant)
                assert r.stop_reason == "absorbed" and r.scalars["oriented"]
                d = _directions(r, 60, seed)
                assert ig.Graph(n=60, edges=list(d), directed=True).is_dag()
                assert r.series["nodes without a route"][-1] == 0


def test_final_graph_does_not_depend_on_order() -> None:
    """Proposition 1: the final numbers u* depend only on the start, not on
    the timing or order of reversals (synchronous against random
    one-at-a-time orders)."""
    for method in ("full", "partial"):
        for seed in range(4):
            edges = _connected_er(50, 80, 10 + seed)
            start = np.random.default_rng(seed).permutation(50).astype(float)
            sync = simulate(M, _graph(50, edges), {"destination": 0, "failures": 0}, initial=start, seed=0,
                            variant=None if method == "full" else "partial")
            for s in range(3):
                asy = simulate(M, _graph(50, edges), {"destination": 0, "failures": 0}, initial=start, seed=s,
                               variant="asynchronous" if method == "full" else "partial-asynchronous")
                assert np.array_equal(sync.node["a"], asy.node["a"]) and np.array_equal(sync.node["b"], asy.node["b"])
                assert sync.scalars["node_reversals"] == asy.scalars["node_reversals"]


def test_routed_nodes_never_reverse() -> None:
    """Proposition 2 and claim 3: a node with a directed path to the
    destination at the start never changes its number, so links between
    such nodes are never reversed."""
    for variant in (None, "partial", "asynchronous", "partial-random-start", "random-start"):
        for seed in range(5):
            edges = _connected_er(80, 130, 20 + seed)
            r = simulate(M, _graph(80, edges), {"destination": 3, "failures": 10}, seed=seed, variant=variant)
            assert r.scalars["routed_nodes_that_reversed"] == 0
            routed = r.node["initially_routed"].astype(bool)
            assert np.all(r.node["reversals"][routed] == 0)


def test_dense_networks_rarely_need_reversals() -> None:
    """Section III: with relatively high connectivity reversals are started
    rarely and do not need long chains: after one link failure from a
    destination-oriented start, fewer failures leave a node without an
    outgoing link at mean degree 8 than at mean degree 2.5, and fewer nodes
    reverse."""
    out = {}
    for m in (100, 320):
        triggered, nodes = 0, 0
        for seed in range(60):
            edges = _connected_er(80, m, 100 + seed)
            r = simulate(M, _graph(80, edges), {"destination": 0, "failures": 1}, seed=seed)
            triggered += r.scalars["initial_sinks"] > 0
            nodes += r.scalars["reversing_nodes"]
        out[m] = (triggered, nodes)
    assert out[320][0] < out[100][0] and out[320][1] < out[100][1]
    assert out[320][0] <= 12


def _list_partial_reversal(n: int, edges: list[tuple[int, int]], order: list[int],
                           dest: int) -> set[tuple[int, int]]:
    """The list form of Section III: a node with no outgoing link reverses
    the links to neighbours not on its list (all links if every neighbour
    is on it) and empties the list; a neighbour whose link was reversed
    puts the node on its list."""
    rank = {v: k for k, v in enumerate(order)}
    arcs = set()
    for u, v in edges:
        lo, hi = (u, v) if (u == dest or (v != dest and rank[u] < rank[v])) else (v, u)
        arcs.add((hi, lo))
    adj: list[set[int]] = [set() for _ in range(n)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    lists: list[set[int]] = [set() for _ in range(n)]
    while True:
        sinks = [i for i in range(n) if i != dest and not any((i, j) in arcs for j in adj[i])]
        if not sinks:
            return arcs
        for i in sinks:
            targets = adj[i] - lists[i] or set(adj[i])
            for j in targets:
                arcs.discard((j, i))
                arcs.add((i, j))
                lists[j].add(i)
            lists[i] = set()


def test_list_form_of_partial_reversal() -> None:
    """The partial reversal method stated with lists (starting empty) and
    in numbered form (a = 0, b from the start order) reach the same
    destination-oriented graph."""
    for seed in range(6):
        n = 40
        edges = _connected_er(n, 70, 40 + seed)
        order = [int(x) for x in np.random.default_rng(seed).permutation(n)]
        heights = np.empty(n)
        for k, v in enumerate(order):
            heights[v] = k
        r = simulate(M, _graph(n, edges), {"destination": 0, "failures": 0}, initial=heights, seed=0,
                     variant="partial")
        assert _directions(r, n, 0) == _list_partial_reversal(n, edges, order, 0)


