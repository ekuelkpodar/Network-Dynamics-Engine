"""Specification of search by a walk in power-law networks of batch B03
(PM-391, engine E1).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, ParamSpec, SearchWalkRule, SourceRef

_T = "tests/verification/test_b03_searchwalk.py::"

SEARCH_WALK = ModelSpec(
    id="PM-391", name="Degree-seeking search", engine="E1",
    summary="A query is passed from node to node, and each node it reaches can see who its neighbours "
            "and their neighbours are. Passing it to the best-connected neighbour not yet visited finds "
            "most of a power-law network in a handful of steps, much faster than passing it at random, "
            "although the last few nodes still take a long time.",
    rule=SearchWalkRule(start_param="start"),
    variants={"random": SearchWalkRule(start_param="start", strategy="random"),
              "first-neighbours": SearchWalkRule(start_param="start", scan="first")},
    params=(
        ParamSpec(name="start", symbol="s", meaning="the node where the search starts", lower=0.0,
                  default=0.0, default_origin="chosen",
                  default_reason="the source starts at random nodes; node 0"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.64.046135",
        implemented_from="L. A. Adamic, R. M. Lukose, A. R. Puniyani, B. A. Huberman, 'Search in "
                         "power-law networks', arXiv:cs/0103016v1 (2001), the preprint of "
                         "Phys. Rev. E 64, 046135 (2001) (all pages read)",
        url="https://arxiv.org/abs/cs/0103016v1",
        read="full",
        locations="Section 2 (Eqs. 1-28: generating functions, second neighbours, the cutoff "
                  "m ~ N^(1/tau)); Section 3 (simulations, Figs. 3-9: search time, half cover, node "
                  "colours, the factor of about 13); Section 4 (Poisson graphs)",
        notes="When every neighbour has been visited the degree-seeking walk takes the random move "
              "(the source does not say what it does then). Ties between neighbours of equal degree "
              "are broken at random. A node counts as found when it has been scanned; the run stops "
              "when the start node's whole component is found. The search time of a node is the step "
              "at which it is first scanned, averaged over all nodes but the start.",
    ),
    verification=(
        _T + "test_second_neighbour_counts_follow_the_generating_functions",
        _T + "test_degree_seeking_finds_half_the_network_within_a_few_steps",
        _T + "test_degree_seeking_covers_the_network_much_faster_than_a_random_walk",
        _T + "test_random_walk_visits_turn_from_white_to_gray_and_black",
        _T + "test_search_time_grows_sublinearly",
    ),
)

SEARCH_WALK_SPECS = (SEARCH_WALK,)
