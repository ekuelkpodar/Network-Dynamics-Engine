"""Specification of k-clique communities of batch B11 (PM-547, engine
E10).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import CliquePercolationRule, ModelSpec, SourceRef
from ._b11 import p, wiring

_T = "tests/verification/test_b11_cliques.py::"
_R = wiring("nodes", "communities", "size_exponent", "largest", "inside", "background", "k",
            "steps")

CLIQUES = ModelSpec(
    id="PM-547", name="Clique percolation", engine="E10",
    summary="Finding communities that overlap, the way people's circles of friends, colleagues "
            "and family do. A community is everything that can be reached by rolling a "
            "complete group of k nodes across the network one node at a time, always keeping "
            "k - 1 of them. A node can sit in several such communities at once, which methods "
            "that cut the network into pieces cannot allow. The strongest links are kept first "
            "and weaker ones let in until one community starts to swallow the rest, which is "
            "where the community structure is richest.",
    rule=CliquePercolationRule(**_R),
    variants={"randomised": CliquePercolationRule(**_R, randomised=True)},
    substrates=("none",),
    params=(
        p("nodes", "N", "number of nodes in the planted network", 1000.0,
          "a thousand, the order of the protein network of the source (2609 nodes) but quick "
          "to analyse many times; the source's own networks are empirical", lower=10.0,
          upper=20000.0),
        p("communities", "N_planted", "number of planted communities", 100.0,
          "a hundred, so that about a third of the nodes sit in two or more of them and "
          "overlaps are common, as the source finds in its data, without so many that "
          "neighbouring communities fuse at k = 4", lower=1.0, upper=5000.0),
        p("size_exponent", "tau", "exponent of the cumulative distribution of planted "
          "community sizes", 1.3, "1.3, inside the range 1 to 1.6 the source's Fig. 4a finds "
          "for the communities of its three networks", origin="source", lower=0.1, upper=5.0),
        p("largest", "s_max", "largest planted community", 40.0,
          "forty nodes, an order of magnitude above k, as in Fig. 4a", lower=3.0,
          upper=20000.0),
        p("inside", "p_in", "chance that two members of a planted community are linked", 0.7,
          "seven in ten: dense enough that a community is made of many overlapping cliques, which is "
          "the picture the source's definition rests on", lower=0.0, upper=1.0),
        p("background", "c_bg", "weak random links per node", 4.0,
          "four, so that a planted community's members have as many links outside it as in "
          "it, and the threshold weight has noise to cut", lower=0.0, upper=100.0),
        p("k", "k", "size of the cliques rolled across the network", 4.0,
          "four, the value the source uses for its word association and protein networks "
          "(and in Figs. 1c, 2 and 3)", origin="source", lower=2.0, upper=20.0),
        p("steps", "steps", "number of threshold weights tried, from keeping the strongest "
          "link to keeping all of them", 25.0, "twenty-five, a change of four percent of the "
          "links a step", lower=1.0, upper=10000.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/nature03607",
        implemented_from="G. Palla, I. Derenyi, I. Farkas and T. Vicsek, 'Uncovering the "
                         "overlapping community structure of complex networks in nature and "
                         "society', arXiv:physics/0506133, the authors' version of the Nature "
                         "435 (2005) 814-818 paper",
        url="https://arxiv.org/abs/physics/0506133",
        read="full",
        locations="The definition of a k-clique community and of adjacent k-cliques (main text "
                  "and Fig. 1c), the requirements a community definition should meet (no "
                  "cut-node or cut-link, overlaps allowed), the method through maximal cliques "
                  "and the clique-clique overlap matrix, the effect of raising k or w*, the "
                  "criterion of lowering w* until the largest community is twice the second "
                  "(with f*), the statistics s_com, d_com, s_ov and m of Fig. 4, Table 1 "
                  "(N_com, <d_com>, <C_com>, <r>), the randomised-graph control, and the "
                  "failure of divisive and agglomerative methods when overlaps are large "
                  "(Fig. 1b and the 'bright' example)",
        notes="The source's results are statements about three empirical networks "
              "(cond-mat co-authorship, South Florida word association, DIP yeast proteins), "
              "which are not bundled; the engine plants overlapping communities in a weighted "
              "random network instead, which lets the communities found be scored against "
              "the ones put in. Reproduced: the communities equal a literal enumeration of "
              "adjacent k-cliques; none has a cut-node; raising k only shrinks or splits "
              "communities, each (k+1)-clique community lying inside a k-clique community; "
              "the w* criterion stops with more than half the links kept (the source asks f* "
              ">= 0.5) and recovers the planted communities to a mean best Jaccard index of "
              "0.45-0.6, losing mainly members that sit in no 4-clique, and it places nodes "
              "planted in several communities in each of them, where a modularity partition "
              "(the source's ref. 18, Clauset-Newman-Moore) on the same network matches "
              "almost none of the planted communities (mean best Jaccard below 0.1), the "
              "failure of agglomerative methods of Fig. 1b; and the degree-preserving randomised control loses "
              "nearly all the community structure. Not reproduced: the power laws of Fig. 4 "
              "and the numbers of Table 1, which belong to the source's data (the planted "
              "size law is put in, so finding it again is not evidence), and the "
              "exponential-then-power-law community degree distribution. The Supplementary "
              "Information is not in the arXiv copy. The w* criterion is read as the onset "
              "of a giant community: early on, with a few small communities, the largest can "
              "be twice the second by chance and fall back, so the step taken is the first "
              "from which the ratio stays at two or more as w* is lowered further.",
    ),
    analytic=("kclique_communities_by_definition", "kclique_adjacency_overlap",
              "community_overlaps", "community_degrees", "community_memberships",
              "shared_node_fraction"),
    verification=(
        _T + "test_the_communities_are_unions_of_adjacent_k_cliques",
        _T + "test_a_community_has_no_cut_node_and_raising_k_shrinks_it",
        _T + "test_the_threshold_criterion_recovers_overlapping_communities",
        _T + "test_a_randomised_network_has_no_rich_community_structure",
    ),
)

CLIQUE_SPECS = (CLIQUES,)
