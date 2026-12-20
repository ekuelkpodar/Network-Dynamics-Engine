"""Specification of jigsaw percolation of batch B11 (PM-509, engine E10).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import JigsawRule, ModelSpec, SourceRef
from ._b11 import p, wiring

_T = "tests/verification/test_b11_jigsaw.py::"
_R = wiring("people", "link", "exponent", "min_degree")

JIGSAW = ModelSpec(
    id="PM-509", name="Jigsaw percolation", engine="E10",
    summary="When can a group of people solve a puzzle together, if each holds one piece? Two "
            "people who know each other and hold pieces that fit put them together; after "
            "that, any two groups that have a pair of acquaintances between them and a pair "
            "of fitting pieces between them merge, even if the acquaintances are not the ones "
            "holding the fitting pieces. The question is how many acquaintances it takes for "
            "everything to end up in one piece. For a ring-shaped puzzle the answer goes as "
            "one over the logarithm of the number of people, far more than it takes just to "
            "connect them, and a social network with a few hugely connected people and many "
            "poorly connected ones fails.",
    rule=JigsawRule(**_R),
    variants={"grid_puzzle": JigsawRule(**_R, puzzle="grid"),
              "star_puzzle": JigsawRule(**_R, puzzle="star"),
              "power_law_people": JigsawRule(**_R, power_law_people=True)},
    substrates=("none",),
    params=(
        p("people", "n", "number of people, and of puzzle pieces", 1000.0,
          "a thousand, the size of the source's simulations (Fig. 5)", origin="source",
          lower=3.0, upper=1e6),
        p("link", "p", "chance that two people know each other (Erdos-Renyi people graph)",
          0.11, "0.11, the critical value the source estimates for the ring of a thousand "
                "pieces (Fig. 5a), so a run solves the puzzle about half the time",
          origin="source", lower=0.0, upper=1.0),
        p("exponent", "alpha", "power of the degree distribution of a power-law people graph, "
          "P(k) ~ k^-alpha", 2.5, "2.5, inside the alpha > 2 of Proposition 1 and typical of "
          "the collaboration networks the source cites", lower=1.01, upper=10.0),
        p("min_degree", "d_min", "smallest degree in a power-law people graph", 3.0,
          "three, the d_min >= 3 the source imposes so that the people graph is connected "
          "(Eq. 3.1)", origin="source", lower=1.0, upper=1e6),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1214/14-aap1041",
        implemented_from="C. D. Brummitt, S. Chatterjee, P. S. Dey and D. Sivakoff, 'Jigsaw "
                         "percolation: what social networks can collaboratively solve a "
                         "puzzle?', arXiv:1207.1927v3, the electronic reprint of the Annals of "
                         "Applied Probability 25 (2015) 2013-2038 paper",
        url="https://arxiv.org/abs/1207.1927",
        read="full",
        locations="Section 2 for the dynamic (Eq. 2.1, Figs. 1-3, and the equivalent "
                  "definition by contraction), Section 3 for Definition 1 of p_c(n), Remark 2 "
                  "on connectivity and the star puzzle, Theorem 1 (ring), Theorem 2 (bounded "
                  "degree), Remark 5 (symmetry), Section 3.2 and Proposition 1 (power-law "
                  "people graphs), and Section 6 with Fig. 5 (simulations of the ring of "
                  "n = 1000, p_c estimated at 0.11, and the number of steps peaking at the "
                  "transition)",
        notes="The step is Eq. 2.1 applied to all clusters at once, so three or more can "
              "merge in one step as in Fig. 2; the verification tests check the final "
              "clusters against the source's contraction definition. Reproduced: the solving "
              "probability on the ring of a thousand crossing one half near the source's "
              "estimate p_c ~ 0.11 (Fig. 5a) and lying between the bounds of Theorem 1; the "
              "number of steps peaking near the transition (Fig. 5b); the star puzzle solved "
              "exactly when the people graph is connected, so its p_c is the connectivity "
              "threshold of Remark 2, while a grid puzzle at twice that threshold is never "
              "solved; the symmetry of Remark 5; and, for Proposition 1, a power-law people "
              "graph (alpha = 2.5, d_min = 3) on the ring puzzle solving about nine times in "
              "ten at n = 10 and never at n = 100. Fig. 3's particular 2 x 2 example is not "
              "checked: its people links are only drawn, and the text layer does not give "
              "them. When the number of pieces is not a perfect square the grid puzzle is the "
              "most nearly square rectangle (25 x 40 at the default thousand). The asymptotic "
              "statements (p_c = Theta(1 / log n), the constants 1/27 and pi^2/6, and P(Solve) "
              "going to zero) are limits that no finite simulation can establish; the source "
              "itself expects slow convergence (Conjecture 1).",
    ),
    analytic=("jigsaw_ring_bounds", "jigsaw_ring_estimate_1000", "er_connectivity_half",
              "jigsaw_by_contraction"),
    verification=(
        _T + "test_the_steps_merge_clusters_as_the_contraction_definition_does",
        _T + "test_the_ring_of_a_thousand_has_its_critical_value_near_0_11",
        _T + "test_the_star_puzzle_is_solved_exactly_when_the_people_are_connected",
        _T + "test_power_law_people_graphs_fail_as_they_grow",
    ),
)

JIGSAW_SPECS = (JIGSAW,)
