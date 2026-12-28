"""Specification of graph pebbling of batch B14 (PM-502, engine E8).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import GraphPebblingRule, ModelSpec, SourceRef
from ._b14 import p, wiring

_T = "tests/verification/test_b14_pebbling.py::"
_R = wiring("pebbles", "target", "request", "cost")

PEBBLING = ModelSpec(
    id="PM-502", name="Graph pebbling", engine="E8",
    summary="Pebbles sit on the nodes of a network. A move takes two pebbles off one node and "
            "puts one of them on a neighbour; the other is lost, like a toll. The question is "
            "whether some sequence of moves can bring a pebble to a chosen node. On the "
            "n-dimensional cube, any 2^n pebbles, however they are spread, are enough, and "
            "the proof is a recipe that only ever moves pebbles towards the target.",
    rule=GraphPebblingRule(**_R),
    variants={
        "farthest": GraphPebblingRule(**_R, distribution="farthest"),
        "search": GraphPebblingRule(**_R, solver="search"),
        "search_toward": GraphPebblingRule(**_R, solver="search", toward_only=True),
        "search_farthest": GraphPebblingRule(**_R, solver="search", distribution="farthest"),
    },
    substrates=("static",),
    params=(
        p("pebbles", "p", "pebbles laid on the graph (-1: 2^n on the n-cube, one per node "
          "otherwise)", -1.0, "the cube's pebbling number 2^n of Theorem 1", origin="source",
          lower=-1.0, upper=1e6),
        p("target", "v", "node the pebbles are brought to (-1: the last node)", 0.0, "node 0",
          lower=-1.0, upper=1e9),
        p("request", "k", "pebbles wanted at the target: 1 (Theorem 2 (i)) or 2 (Theorem 2 (ii))",
          1.0, "one, the game of Theorem 1", origin="source", lower=1.0, upper=2.0),
        p("cost", "w", "pebbles removed by a step (one is placed on a neighbour)", 2.0,
          "two, the game of Lagarias and Saks in the source", origin="source", lower=2.0,
          upper=1e3),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1137/0402041",
        implemented_from="F. R. K. Chung, 'Pebbling in hypercubes', SIAM J. Discrete Math. 2 "
                         "(1989) 467-472",
        url="https://doi.org/10.1137/0402041",
        read="full",
        locations="Section 1 (the game, Theorem 1), Section 2 (Theorem 2 and its proof, cases "
                  "(a1)-(b3), Theorem 2', Theorem 3 with costs p_i, Theorem 4), Section 3 (the "
                  "pebbling number, Facts 1-12, products and Theorem 5), Section 4 (Questions "
                  "1-5)",
        substitute=False,
        notes="Read from a course copy of the published article (the journal's typeset pages "
              "467-472). The proof of Theorem 2 is implemented as the planning algorithm; the "
              "generalisations (Theorem 2', the lattice version Theorem 4, Theorem 6) are not. "
              "Fact 10 says the a_i count the vertices of each path, but only edge counts agree "
              "with Fact 4 and with Fact 12, so edges are used (REGISTRY_ISSUES 39.B).",
    ),
    analytic=("cube_pebbling_number", "cube_two_pebble_threshold", "path_pebbling_number",
              "complete_pebbling_number", "clique_product_pebbling_number",
              "path_product_pebbling_number", "tree_pebbling_number", "exact_pebbling_number"),
    verification=(
        _T + "test_every_distribution_of_2_to_the_n_reaches_the_target",
        _T + "test_random_distributions_on_larger_cubes",
        _T + "test_2_to_the_n_minus_1_on_the_antipode_fail",
        _T + "test_two_pebbles_above_the_theorem_2_threshold",
        _T + "test_theorem_3_with_costlier_steps",
        _T + "test_pebbling_numbers_of_paths_cliques_and_products",
        _T + "test_tree_pebbling_number_of_fact_10",
        _T + "test_question_answers_star_and_k3_times_p3",
    ),
)

PEBBLING_SPECS = (PEBBLING,)
