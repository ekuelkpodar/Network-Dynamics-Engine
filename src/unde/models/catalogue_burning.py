"""Specification of graph burning of batch B04 (PM-499, engine E2).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import GraphBurningRule, ModelSpec, SourceRef

_T = "tests/verification/test_b04_burning.py::"

GRAPH_BURNING = ModelSpec(
    id="PM-499", name="Graph burning", engine="E2",
    summary="A contagion spreads one step per round along every link, and in each round one more node "
            "of your choice catches fire as a new source. The burning number is the fewest rounds that "
            "burn the whole network; it measures how fast a contagion can be made to reach everyone. A "
            "path of n nodes needs the ceiling of the square root of n rounds.",
    rule=GraphBurningRule(),
    variants={"center-first": GraphBurningRule(strategy="center-first"),
              "farthest": GraphBurningRule(strategy="farthest"),
              "sequence": GraphBurningRule(strategy="sequence")},
    params=(),
    source=SourceRef(
        registry_source="https://doi.org/10.1080/15427951.2015.1103339",
        implemented_from="A. Bonato, J. Janssen, E. Roshanbin, 'How to burn a graph', Internet "
                         "Mathematics 12, 85-100 (2016), the published article (all pages read)",
        url="https://doi.org/10.1080/15427951.2015.1103339",
        read="full",
        locations="Burning process and burning sequence, Section 1 and Fig. 1; Eq. (2.1), Theorems 2.1, 2.4, "
                  "2.7, 2.9, Corollaries 2.3, 2.5, 2.10, Lemma 2.11, Corollary 2.15; Theorems 3.1, 3.2, 3.5; "
                  "ILT model and Theorem 4.1",
        notes="The source studies the best possible sequence, not a rule for choosing sources; the "
              "random, center-first and farthest strategies are chosen, and the exact burning number is "
              "computed by search for small graphs (analytic burning_number). A round in which the spread "
              "burns the last nodes needs no source.",
    ),
    analytic=("burning_number", "burning_number_path", "path_burning_sequence", "burning_rounds",
              "is_burning_sequence", "burning_bounds", "ilt_graph"),
    verification=(
        _T + "test_engine_rounds_match_the_burning_process",
        _T + "test_paths_and_cycles_need_ceil_root_n_rounds",
        _T + "test_small_graph_values_and_bounds",
        _T + "test_burning_sequence_criterion_and_spanning_trees",
        _T + "test_complement_bounds",
        _T + "test_ilt_graphs_keep_or_add_one_to_the_burning_number",
        _T + "test_center_first_burns_within_radius_plus_one",
    ),
)

GRAPH_BURNING_SPECS = (GRAPH_BURNING,)
