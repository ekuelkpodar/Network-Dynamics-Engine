"""Specification of limited imitation contagion of batch B01 (PM-386, engine
E1).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import LimitedImitationRule, ModelSpec, SourceRef

_T = "tests/verification/test_b01_imitation_limited.py::"

LIMITED_IMITATION = ModelSpec(
    id="PM-386", name="Limited imitation contagion", engine="E1",
    summary="Everyone looks at their neighbours at the same time and adopts a behaviour if enough "
            "of them have it, but drops it again if too many do. Each person has an 'on' "
            "threshold between 0 and 1/2 and an 'off' threshold between 1/2 and 1. The share of "
            "adopters can settle, oscillate or move chaotically, and which one happens can depend "
            "on who adopted first.",
    rule=LimitedImitationRule(states=("S0", "S1"), response="deterministic"),
    variants={"probabilistic": LimitedImitationRule(states=("S0", "S1"), response="probabilistic")},
    params=(),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.110.158701",
        implemented_from="P. S. Dodds, K. D. Harris, C. M. Danforth, 'Limited Imitation Contagion on "
                         "Random Networks: Chaos, Universality, and Unpredictability', Phys. Rev. Lett. "
                         "110, 158701 (2013): the authors' version arXiv:1208.0255v2 (all pages read)",
        url="https://arxiv.org/pdf/1208.0255",
        read="full",
        locations="The model paragraphs (binary states S0, S1; discrete time; synchronous updates; "
                  "single seed; response F_i of the fraction phi_i,t of sampled nodes in S1); the tent "
                  "map T2 (Fig. 1A); the deterministic on-off response with phi_on uniform on [0, 1/2] "
                  "and phi_off uniform on [1/2, 1], phi_on <= phi < phi_off (Fig. 1B), whose average is "
                  "T2; the classes P-R, P-F, D-R, D-F; Fig. 2 (orbit diagrams, collapse of D-F above "
                  "k_avg of about 17, fixed point 2/3 of T2) and its simulation details; Fig. 3 and the "
                  "text on it (N = 10^4, k_avg = 30: 7515 of 10^4 seeds give lasting spreading; about "
                  "10% of nodes change state per step after the collapse)",
        notes="The main rule is the source's D-F class (deterministic responses on a fixed network), "
              "which the registry row describes; the variant 'probabilistic' is its P-F class (tent "
              "map on a fixed network). The rewiring classes P-R and D-R (each update samples k_i "
              "randomly chosen nodes) are not built: the source does not say whether a node can "
              "sample itself or the same node twice. The source does not say what a node without "
              "neighbours does (its phi is undefined); here it keeps its state. On and off "
              "thresholds are drawn once per run, after the seed. The source's networks are "
              "Erdos-Renyi graphs; here any undirected network without weights can be given. A run "
              "ends when an update changes nothing; a cycle runs to the step limit.",
    ),
    analytic=("tent_map",),
    verification=(
        _T + "test_deterministic_updates_follow_the_on_off_thresholds",
        _T + "test_both_responses_average_to_the_tent_map",
        _T + "test_seeds_that_spread_on_a_network_like_figure_3",
        _T + "test_low_degree_settles_and_higher_degree_oscillates",
    ),
)

IMITATION_LIMITED_SPECS = (LIMITED_IMITATION,)
