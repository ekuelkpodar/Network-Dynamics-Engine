"""Unit tests for the percolation models added to engine E10: greedy leaf removal,
directed percolation and invasion percolation."""

from __future__ import annotations

import numpy as np
import pytest

from unde import ensemble, simulate
from unde.engines import ENGINES, engine_for
from unde.engines import structural as sk
from unde.models import get
from unde.spec import StructuralRule
from unde.substrates import directed_lattice, from_spec, lattice, path, ring
from unde.substrates.static import StaticGraph


def test_rule_kinds_pick_their_engine() -> None:
    assert engine_for("E10", get("PM-243").rule) is ENGINES["E10"]
    growth = engine_for("E10", get("PM-075").rule)
    invasion = engine_for("E10", get("PM-077").rule)
    assert growth is not ENGINES["E10"] and invasion is not growth
    assert engine_for("E10", get("PM-075").rule_for("site")) is growth
    assert engine_for("E10", get("PM-077").rule_for("bond")) is invasion
    with pytest.raises(ValueError, match="occupation"):
        StructuralRule(process="leaf-removal", occupation="p")
    with pytest.raises(ValueError, match="occupation"):
        StructuralRule(process="k-core", k="k")


def test_leaf_removal_by_hand() -> None:
    """A triangle 0-1-2 with a tail 2-3-4-5: the leaf 5 goes with 4, which leaves 3 a
    leaf; 3 goes with 2, which leaves 0-1 a single link; 0 goes with 1.  No core.
    Without node 5 the tail is 2-3-4: 4 goes with 3 and the triangle is the core."""
    tail = StaticGraph.from_edges(6, [0, 1, 2, 2, 3, 4], [1, 2, 0, 3, 4, 5])
    r = simulate("PM-243", tail)
    assert r.scalars["core_size"] == 0 and r.scalars["core_edges"] == 0 and r.scalars["n_rounds"] == 3
    assert r.node["final_state"].tolist() == [0, 1, 1, 0, 1, 0]
    assert r.series["core"].tolist() == [6, 4, 2, 0, 0]
    short = StaticGraph.from_edges(6, [0, 1, 2, 2, 3], [1, 2, 0, 3, 4])  # node 5 has no links
    r = simulate("PM-243", short)
    assert r.scalars["core_size"] == 3 and r.scalars["core_edges"] == 3
    assert r.node["final_state"].tolist() == [2, 2, 2, 1, 0, 0]
    assert r.scalars["core_fraction"] == 0.5 and r.scalars["core_edges_per_node"] == 0.5


def test_directed_lattice_generator() -> None:
    g = directed_lattice(6, 3)
    assert g.directed and g.n_nodes == 24 and g.n_edges == 36
    assert np.all(g.out_degree[:18] == 2) and np.all(g.out_degree[18:] == 0)
    assert np.all(g.in_degree[6:] == 2) and np.all(g.in_degree[:6] == 0)
    out = [g.indices[g.indptr[u]:g.indptr[u + 1]].tolist() for u in range(g.n_nodes)]
    assert out[0] == [6, 7] and out[5] == [6, 11]  # even row: j and j + 1, closed into a ring
    assert out[6] == [12, 17] and out[7] == [12, 13]  # odd row: j - 1 and j
    assert from_spec(g.spec.to_dict()).fingerprint() == g.fingerprint()  # type: ignore[union-attr]
    with pytest.raises(ValueError):
        directed_lattice(1, 3)


def test_directed_percolation_limits_and_reproducibility() -> None:
    g = directed_lattice(31, 12)
    for variant in (None, "site"):
        full = simulate("PM-075", g, p=1.0, initial=[15], variant=variant)
        # with everything open the cluster is the whole cone: 1 + 2 + ... + 13 sites
        assert full.scalars["cluster_size"] == 91 and full.scalars["duration"] == 12
        assert full.series["active"].tolist() == [*range(1, 14), 0]
        none = simulate("PM-075", g, p=0.0, initial=[15], variant=variant)
        assert none.scalars["cluster_size"] == 1 and none.scalars["duration"] == 0
        a = simulate("PM-075", g, p=0.7, initial=[15], seed=4, variant=variant)
        b = simulate("PM-075", g, p=0.7, initial=[15], seed=4, variant=variant)
        assert np.array_equal(a.node["reached_at"], b.node["reached_at"])
        e = ensemble("PM-075", g, p=0.7, initial=[15], seed=4, n=3, variant=variant)
        assert e.scalars["cluster_size"][0] == a.scalars["cluster_size"]
        cut = simulate("PM-075", g, p=1.0, initial=[15], variant=variant, max_steps=5)
        assert cut.stop_reason == "step-limit" and cut.scalars["n_active"] == 6
    # a directed cycle: every node is reached once and the run ends
    cycle = StaticGraph.from_edges(5, [0, 1, 2, 3, 4], [1, 2, 3, 4, 0], directed=True)
    r = simulate("PM-075", cycle, p=1.0, initial=[2])
    assert r.scalars["cluster_size"] == 5 and r.scalars["duration"] == 4 and r.stop_reason == "absorbed"
    with pytest.raises(ValueError, match="directed"):
        simulate("PM-075", ring(10), p=0.5)


def test_invasion_on_a_path_and_errors() -> None:
    """On a path the invader has one way to go: from node 0 it takes 1, 2, ... in order,
    whatever the random numbers are, and reaches the sink at the far end last."""
    g = path(9)
    r = simulate("PM-077", g, sink=[8], initial=[0])
    assert r.node["invasion_order"].tolist() == list(range(9))
    assert r.scalars["n_moves"] == 8 == r.scalars["breakthrough_move"] and r.stop_reason == "absorbed"
    assert r.scalars["largest_accepted"] == r.node["random_number"][1:].max()
    # from the middle with the sink at one end: with trapping nothing is cut off before breakthrough ...
    mid = simulate("PM-077", g, sink=[8], initial=[4], trapping="on", stop_at="end")
    # ... but the side away from the sink has no way out from the start
    assert mid.node["final_state"].tolist() == [2, 2, 2, 2, 1, 1, 1, 1, 1]
    assert mid.scalars["n_trapped"] == 4 and mid.scalars["n_invaded"] == 5
    bond = simulate("PM-077", g, sink=[8], initial=[0], variant="bond")
    assert bond.node["invasion_order"].tolist() == list(range(9)) and "random_number" not in bond.node
    grid = lattice([5, 5], periodic=False)
    for bad, message in (({"sink": [0.5]}, "node numbers"), ({"sink": [3, 3]}, "distinct"),
                         ({"sink": [25]}, "outside"), ({"sink": [4], "trapping": "maybe"}, "one of")):
        with pytest.raises(ValueError, match=message):
            simulate("PM-077", grid, initial=[0], **bad)
    with pytest.raises(ValueError, match="also be a sink"):
        simulate("PM-077", grid, sink=[0, 1], initial=[0])
    with pytest.raises(ValueError, match="site version"):
        simulate("PM-077", grid, sink=[24], initial=[0], variant="bond", trapping="on")
    with pytest.raises(ValueError, match="undirected"):
        simulate("PM-077", directed_lattice(4, 2), sink=[11], initial=[0])
    a = simulate("PM-077", grid, sink=[24], initial=[0], seed=9)
    b = simulate("PM-077", grid, sink=[24], initial=[0], seed=9)
    assert np.array_equal(a.node["invasion_order"], b.node["invasion_order"])
    e = ensemble("PM-077", grid, sink=[24], initial=[0], seed=9, n=3)
    assert e.scalars["n_invaded"][0] == a.scalars["n_invaded"]


def test_cut_off_regions_kernel() -> None:
    """Path 0-1-2-3-4-5-6 with node 3 just closed and an exit at node 6: the side 0-1-2 is
    cut off, the side 4-5-6 is not.  With an exit at each end nothing is cut off."""
    g = path(7)
    indices = g.indices.astype(np.int64)
    is_open = np.ones(7, np.bool_)
    is_open[3] = False
    exits = np.zeros(7, np.bool_)
    exits[6] = True
    work = [np.zeros(7, np.int64), np.empty(7, np.int64), np.empty(7, np.int64), np.empty(7, np.int64)]
    starts = np.array([2, 4])
    for base, safe in ((1, True), (3, False)):  # the marker values of a call must exceed all earlier ones
        n = sk.cut_off_regions(g.indptr, indices, is_open, exits, starts, safe, work[0], base,
                               work[1], work[2], work[3])
        assert sorted(work[3][:n].tolist()) == [0, 1, 2]
    exits[0] = True
    assert sk.cut_off_regions(g.indptr, indices, is_open, exits, starts, False, work[0], 10,
                              work[1], work[2], work[3]) == 0
