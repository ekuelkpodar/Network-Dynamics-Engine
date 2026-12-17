"""Verification of PM-527, Perlman's spanning tree algorithm for bridges
in an extended LAN (SIGCOMM 1985)."""

from __future__ import annotations

from collections import deque
from typing import Any

import igraph as ig
import numpy as np

from unde import simulate
from unde.models.catalogue import SPECS
from unde.substrates import StaticGraph

M = next(s for s in SPECS if s.id == "PM-527")
P: dict[str, float] = {"lans": 0, "hello": 2, "max_age": 20, "loss": 0.0, "fail": 0}


def _graph(n: int, edges: list[tuple[int, int]]) -> StaticGraph:
    e = np.asarray(edges, np.int64)
    return StaticGraph.from_edges(n, e[:, 0], e[:, 1])


def _connected_er(n: int, m: int, seed: int) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    while True:
        g = ig.Graph.Erdos_Renyi(n, m=m)
        g.permute_vertices(rng.permutation(n).tolist())
        if g.is_connected():
            return [tuple(e) for e in g.get_edgelist()]


def _extended_lan(n_lans: int, n_bridges: int, seed: int) -> list[tuple[int, int]]:
    """Bridges (nodes from n_lans on) attached to two or three random LANs,
    redrawn until connected."""
    rng = np.random.default_rng(seed)
    while True:
        edges = []
        for b in range(n_lans, n_lans + n_bridges):
            for lan in rng.choice(n_lans, int(rng.integers(2, 4)), replace=False):
                edges.append((int(lan), b))
        if ig.Graph(n=n_lans + n_bridges, edges=edges).is_connected():
            return edges


def _expected(r: Any, bridge_nodes: list[int], lan_members: dict[int, list[int]]) -> None:
    """Root = lowest ID; distances are hop counts over LANs; the Designated
    Bridge of a LAN is its closest bridge (lowest ID on ties); exactly the
    Root links and Designated links forward, and they form a tree."""
    bid, dist = r.node["bridge_id"], r.node["distance"]
    root = min(bridge_nodes, key=lambda v: bid[v])
    assert r.scalars["root"] == root and r.scalars["agreed_root"] and r.scalars["tree"]
    adj: dict[int, set[int]] = {v: set() for v in bridge_nodes}
    for members in lan_members.values():
        for a in members:
            adj[a] |= set(members) - {a}
    hops = {root: 0}
    queue = deque([root])
    while queue:
        a = queue.popleft()
        for b in adj[a]:
            if b not in hops:
                hops[b] = hops[a] + 1
                queue.append(b)
    assert all(dist[v] == hops[v] for v in bridge_nodes)
    ev = r.events
    for lan, members in lan_members.items():
        best = min(members, key=lambda v: (hops[v], bid[v]))
        on = [i for i in range(ev["port_bridge"].size) if int(ev["port_lan"][i]) == lan]
        des = [int(ev["port_bridge"][i]) for i in on if ev["port_designated"][i]]
        assert des == [best]
    assert set(np.unique(ev["port_state"])) <= {0, 2}  # BACKUP or FORWARDING only


def test_bridges_form_the_shortest_path_tree() -> None:
    """Analysis: exactly one Root (the lowest ID), each bridge at its least
    hop distance, a tree spanning every LAN; ``random-ids`` ranks bridges
    at random and still finds the tree of the lowest ID."""
    for seed in range(4):
        edges = _connected_er(50, 90, seed)
        for variant in (None, "random-ids"):
            r = simulate(M, _graph(50, edges), P, seed=seed, variant=variant)
            assert r.stop_reason == "absorbed"
            # every link is a LAN named by its two bridges; check per bridge
            bid, dist = r.node["bridge_id"], r.node["distance"]
            g = ig.Graph(n=50, edges=edges)
            root = int(np.argmin(bid))
            assert r.scalars["root"] == root and r.scalars["tree"] and r.scalars["agreed_root"]
            assert np.array_equal(dist, np.asarray(g.distances(source=root)[0]))
            ev = r.events
            # every LAN forwards on its Designated port; it joins two bridges of the tree when both
            # ends forward, which happens on exactly 49 LANs (a tree on 50 bridges)
            ends = [(min(a, b), max(a, b)) for a, b in zip(ev["port_bridge"], ev["port_lan"], strict=True)]
            fwd_ends = [e for e, st in zip(ends, ev["port_state"], strict=True) if st == 2]
            assert len(set(fwd_ends)) == len(edges)
            assert sum(fwd_ends.count(e) == 2 for e in set(fwd_ends)) == 49
            assert int(ev["port_designated"].sum()) == len(edges)


def test_multiaccess_lans_get_one_designated_bridge() -> None:
    """LANs with several bridges (nodes below ``lans``): one Designated
    Bridge per LAN, the closest to the Root with the lowest ID on ties."""
    for seed in range(4):
        n_l, n_b = 25, 40
        edges = _extended_lan(n_l, n_b, seed)
        r = simulate(M, _graph(n_l + n_b, edges), {**P, "lans": n_l}, seed=seed, variant="random-ids")
        assert r.stop_reason == "absorbed"
        members: dict[int, list[int]] = {lan: [] for lan in range(n_l)}
        for lan, b in edges:
            members[lan].append(b)
        _expected(r, list(range(n_l, n_l + n_b)), members)


def test_no_loops_without_lost_messages() -> None:
    """If no messages are lost no transient loop forms: links that carry
    data (FORWARDING and PRE-BACKUP) never hold a cycle, from start-up and
    through a Root failure."""
    for seed in range(4):
        edges = _connected_er(60, 120, 10 + seed)
        for fail in (0, 120):
            r = simulate(M, _graph(60, edges), {**P, "fail": fail}, seed=seed, variant="random-ids")
            assert r.scalars["loop_ticks"] == 0 and r.scalars["tree"]
            assert r.series["loop"].max() == 0


def test_convergence_time_grows_with_diameter() -> None:
    """'The algorithm converges in time proportional to the diameter':
    on rings of L bridges the Root and distances are computed by tick
    L/2 + 1, well within twice the round trip (2 L ticks)."""
    ticks = []
    for n in (6, 12, 24, 48):
        r = simulate(M, _graph(n, [(i, (i + 1) % n) for i in range(n)]), {**P, "max_age": 40}, seed=1)
        assert r.scalars["tree"]
        ticks.append(r.scalars["computed_tick"])
        assert r.scalars["computed_tick"] <= 2 * n
    assert ticks == [n // 2 + 1 for n in (6, 12, 24, 48)]


def test_one_hello_per_lan_per_hello_time() -> None:
    """Bandwidth: without topology changes one HELLO per HELLO TIME on each
    LAN, however many bridges the LAN or the network holds."""
    for hello in (1, 2, 4):
        edges = _extended_lan(30, 60, 7)
        r = simulate(M, _graph(90, edges), {**P, "lans": 30, "hello": hello}, seed=1)
        assert r.scalars["hellos_per_lan_per_hello_time"] == 1.0


def test_root_failure_elects_the_next_root() -> None:
    """When the Root fails its information ages out after MAX-AGE, the next
    lowest ID becomes Root and a new tree is computed within MAX-AGE plus
    twice the propagation time."""
    edges = _connected_er(60, 140, 3)
    diameter = ig.Graph(n=60, edges=edges).diameter()
    for seed in range(3):
        r = simulate(M, _graph(60, edges), {**P, "fail": 150}, seed=seed, variant="random-ids")
        bid = r.node["bridge_id"]
        failed = r.scalars["failed"]
        assert bid[failed] == 0 and r.scalars["root_id"] == 1
        assert r.scalars["agreed_root"] and r.scalars["tree"]
        assert 150 + 20 <= r.scalars["computed_tick"] <= 150 + 20 + 2 * (diameter + 2)


def test_tree_is_deterministic_under_message_loss() -> None:
    """'The computed topology is deterministic': with 20 % of HELLO copies
    lost the run settles on the same link states as without losses."""
    edges = _connected_er(60, 120, 5)
    base = simulate(M, _graph(60, edges), P, seed=0).events["port_state"]
    for seed in range(4):
        r = simulate(M, _graph(60, edges), {**P, "loss": 0.2}, seed=seed)
        assert r.stop_reason == "absorbed" and r.scalars["tree"]
        assert np.array_equal(r.events["port_state"], base)
