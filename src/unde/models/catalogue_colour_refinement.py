"""Specification of colour refinement / Weisfeiler-Leman of batch B03
(PM-496, engine E1).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ColourRefinementRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b03_colour_refinement.py::"

COLOUR_REFINEMENT = ModelSpec(
    id="PM-496", name="Colour refinement (Weisfeiler-Leman)", engine="E1",
    summary="Every vertex repeatedly takes a new colour made of its old colour and the colours of its "
            "neighbours, until no colour class splits any more. Two graphs whose final colour counts "
            "differ cannot be isomorphic. The two-dimensional version colours pairs of vertices and "
            "tells more graphs apart, but Cai, Fürer and Immerman built pairs of different graphs "
            "that any fixed dimension cannot tell apart.",
    rule=ColourRefinementRule(split_param="split"),
    variants={"two-dimensional": ColourRefinementRule(split_param="split", dimension=2)},
    params=(
        ParamSpec(name="split", symbol="s", meaning="first vertex of the second graph when the network "
                  "is two graphs side by side (0: one graph)", lower=0.0, default=0.0,
                  default_origin="chosen", default_reason="one graph; the source compares two graphs G "
                  "and H, given here as their disjoint union"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1007/bf01305232",
        implemented_from="J.-Y. Cai, M. Fürer, N. Immerman, 'An optimal lower bound on the number of "
                         "variables for graph identification', Combinatorica 12(4), 389-410 (1992) "
                         "(copy of the article on N. Immerman's home page, all pages read)",
        url="https://doi.org/10.1007/bf01305232",
        read="full",
        locations="Section 5 (the k-dimensional Weisfeiler-Lehman method), Section 6 (graphs X_k, "
                  "Lemmas 6.1-6.3, Theorem 6.4), Section 1 (colour refinement identifies almost all "
                  "graphs, citing Babai, Erdős and Selkow)",
        notes="Dimensions 1 and 2 are given; dimension 2 is limited to 400 vertices because it keeps "
              "a colour for every ordered pair. Two graphs are compared by refining their disjoint "
              "union, so that colours mean the same in both.",
    ),
    verification=(
        _T + "test_colour_refinement_misses_regular_graphs",
        _T + "test_gadget_has_the_stated_automorphisms",
        _T + "test_twists_give_two_graphs",
        _T + "test_cfi_pair_is_not_told_apart",
        _T + "test_almost_all_random_graphs_are_identified",
        _T + "test_refinement_stabilises_within_n_rounds",
    ),
)

COLOUR_REFINEMENT_SPECS = (COLOUR_REFINEMENT,)
