"""A2: labelled fixtures round-trip with isolates; weak and strong components."""

import numpy as np
import pytest

from unde.toolkit.topology import (
    LabelledGraph,
    directed_weak_strong,
    same_edge_count_pair,
    same_structure,
    undirected_with_isolate,
)


def test_undirected_round_trip_keeps_isolate_and_components(tmp_path):
    g = undirected_with_isolate()
    back = LabelledGraph.load(g.save(tmp_path / "g.json"))
    assert same_structure(g, back)
    assert back.digest() == g.digest()
    assert back.isolates() == ["f"]
    assert back.components() == [["a", "b", "c"], ["d", "e"], ["f"]]
    s = back.to_static()
    assert s.n_nodes == 6 and s.n_edges == 4


def test_directed_weak_and_strong_components():
    g = LabelledGraph.from_json(directed_weak_strong().to_json())
    assert g.directed
    assert g.components("weak") == [["a", "b", "c", "d"], ["e"]]
    assert g.components("strong") == [["a", "b", "c"], ["d"], ["e"]]


def test_labels_keep_given_order_not_sorted():
    g = LabelledGraph.from_edges(["zeta", "alpha", "mid"], [("alpha", "zeta")])
    assert g.labels == ("zeta", "alpha", "mid")
    assert g.edges == ((0, 1),)
    assert LabelledGraph.from_json(g.to_json()).labels == g.labels


def test_from_adjacency_and_components_agree():
    a = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    g = LabelledGraph.from_adjacency(["p", "q", "r", "s"], a)
    h = LabelledGraph.from_components([["p", "q"], ["r"], ["s"]])
    assert g.components() == h.components() == [["p", "q"], ["r"], ["s"]]
    assert not g.directed
    d = LabelledGraph.from_adjacency(["x", "y"], [[0, 1], [0, 0]])
    assert d.directed and d.components("strong") == [["x"], ["y"]]


def test_weights_survive_and_multiedges_need_consent():
    g = LabelledGraph.from_edges("abc", [("a", "b"), ("b", "c")], [2.5, 0.5])
    assert LabelledGraph.from_json(g.to_json()).weights == (2.5, 0.5)
    with pytest.raises(ValueError, match="duplicate"):
        LabelledGraph.from_edges("ab", [("a", "b"), ("b", "a")])
    m = LabelledGraph.from_edges("ab", [("a", "b"), ("b", "a")], multiedges="sum")
    assert m.weights == (2.0,) and m.warnings


@pytest.mark.parametrize("bad", [
    dict(labels="ab", edges=[("a", "a")]),
    dict(labels="ab", edges=[("a", "z")]),
    dict(labels=["a", "a"], edges=[]),
])
def test_invalid_input_is_rejected(bad):
    with pytest.raises(ValueError):
        LabelledGraph.from_edges(bad["labels"], bad["edges"])


def test_invalid_adjacency_is_rejected():
    with pytest.raises(ValueError, match="non-finite"):
        LabelledGraph.from_adjacency("ab", [[0, np.nan], [1, 0]])
    with pytest.raises(ValueError, match="symmetric"):
        LabelledGraph.from_adjacency("ab", [[0, 1], [0, 0]], directed=False)
    with pytest.raises(ValueError, match="self-loop"):
        LabelledGraph.from_adjacency("ab", [[1, 0], [0, 0]])


def test_two_graphs_with_identical_edge_counts_differ_in_components():
    hexagon, triangles = same_edge_count_pair()
    assert hexagon.n_edges == triangles.n_edges == 6
    assert sorted(hexagon.degree().values()) == sorted(triangles.degree().values())
    assert len(hexagon.components()) == 1 and len(triangles.components()) == 2
    assert hexagon.digest() != triangles.digest()
