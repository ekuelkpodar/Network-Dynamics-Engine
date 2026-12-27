"""PM-547, k-clique communities (clique percolation).

Checked against G. Palla, I. Derenyi, I. Farkas and T. Vicsek,
'Uncovering the overlapping community structure of complex networks in
nature and society', arXiv:physics/0506133 (Nature 435 (2005)
814-818): the definition through adjacent k-cliques, the requirement of
no cut-node, the effect of raising k, the w* criterion and the
randomised-graph control.  The source's own networks are empirical and
not bundled, so the engine plants communities and scores what it finds.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from unde import simulate
from unde.analytic_cliquepercolation import (
    community_degrees,
    community_memberships,
    community_overlaps,
    kclique_adjacency_overlap,
    kclique_communities_by_definition,
    shared_node_fraction,
)
from unde.engines.e10_cliques import clique_communities
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-547")


def _fig_1c() -> nx.Graph:
    """Three 4-clique communities in the arrangement of Fig. 1c: the first shares a
    single node with the second and two nodes and a link with the third."""
    g = nx.Graph()
    blue = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3), (1, 4), (2, 4), (3, 4)]
    yellow = [(4, 5), (4, 6), (4, 7), (5, 6), (5, 7), (6, 7), (6, 8), (7, 8), (5, 8)]
    green = [(7, 8), (7, 9), (8, 9), (7, 10), (8, 10), (9, 10), (9, 11), (10, 11), (8, 11)]
    g.add_edges_from(blue + yellow + green)
    return g


def test_the_communities_are_unions_of_adjacent_k_cliques() -> None:
    """The maximal-clique route of the source equals the literal definition."""
    assert kclique_adjacency_overlap(4) == 3
    g = _fig_1c()
    found = clique_communities(g, 4)
    assert found == kclique_communities_by_definition(g.number_of_nodes(), g.edges(), 4)
    assert sorted(len(c) for c in found) == [5, 5, 5]
    overlaps = sorted(community_overlaps(found).values())
    assert overlaps == [1, 2]                     # one node with one, two nodes with the other
    assert sorted(community_degrees(found)) == [1, 1, 2]
    assert max(community_memberships(12, found)) == 2
    assert abs(shared_node_fraction(12, found) - (1 + 3 + 2) / 15) < 1e-12
    rng = np.random.default_rng(3)
    for trial in range(12):
        n, p, k = 30 + trial, 0.25 + 0.02 * trial, 3 + trial % 3
        g = nx.gnp_random_graph(n, p, seed=int(rng.integers(1 << 30)))
        assert clique_communities(g, k) == kclique_communities_by_definition(n, g.edges(), k)


def test_a_community_has_no_cut_node_and_raising_k_shrinks_it() -> None:
    """No community has a cut-node, and every (k+1)-clique community lies inside a
    k-clique community, so raising k shrinks and splits communities."""
    g = nx.gnp_random_graph(120, 0.12, seed=5)
    for k in (3, 4, 5):
        for community in clique_communities(g, k):
            union = nx.Graph()
            for clique in nx.find_cliques(g.subgraph(community)):
                if len(clique) >= k:
                    union.add_edges_from((a, b) for i, a in enumerate(clique)
                                         for b in clique[i + 1:])
            assert set(union.nodes) == set(community)
            assert not list(nx.articulation_points(union))
            assert not list(nx.bridges(union))
        lower, higher = clique_communities(g, k), clique_communities(g, k + 1)
        assert all(any(h <= low for low in lower) for h in higher)
        if higher:
            assert len(higher[0]) <= len(lower[0])


def test_the_threshold_criterion_recovers_overlapping_communities() -> None:
    """Lowering w* until the largest community is twice the second finds the planted
    communities, overlaps included, where a modularity partition cannot."""
    recoveries = []
    for seed in (1, 2):
        run = simulate(MODEL, None, seed=seed)
        sc = run.scalars
        assert run.stop_reason == "absorbed"
        recoveries.append(sc["recovery"])
        assert sc["f_star"] >= 0.5                 # the source keeps f* >= 0.5
        assert sc["max_membership"] >= 3 and sc["overlapping_nodes"] > 100
        assert sc["overlap_recall"] > 0.4
        assert sc["overlap_recall"] > sc["overlap_recall_modularity"] + 0.3
        assert sc["recovery"] > sc["recovery_modularity"] + 0.3
        # the series shows the communities appearing as weaker links are let in
        counts = np.asarray(run.series["communities"])
        assert counts[0] <= counts[: sc["chosen_step"] + 1].max()
    assert np.mean(recoveries) > 0.45


def test_a_randomised_network_has_no_rich_community_structure() -> None:
    """The source's control: rewiring the links at random, degrees kept, leaves only
    a few small communities."""
    for seed in (1, 2):
        planted = simulate(MODEL, None, seed=seed).scalars
        rewired = simulate(MODEL, None, variant="randomised", seed=seed).scalars
        assert rewired["n_links"] == planted["n_links"]
        assert rewired["largest"] <= 8 < planted["largest"]
        assert rewired["n_communities"] < 0.5 * planted["n_communities"]
        assert rewired["recovery"] < 0.1 < planted["recovery"]
