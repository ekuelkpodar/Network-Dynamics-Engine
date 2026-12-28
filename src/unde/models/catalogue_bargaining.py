"""Specification of bargaining in stationary networks of batch B14 (PM-404, engine E11).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, NetworkBargainingRule, SourceRef
from ._b14 import p, wiring

_T = "tests/verification/test_b14_bargaining.py::"
_R = wiring("delta", "tolerance", "link_probability")

BARGAINING = ModelSpec(
    id="PM-404", name="Network bargaining", engine="E11",
    summary="People sit at the nodes of a network and can only deal with their neighbours. "
            "Each round a random link is picked, one of its two ends proposes how to split a "
            "pound, and the other accepts or holds out; those who agree leave and identical "
            "newcomers take their place. Everyone is patient but not endlessly so. A player's "
            "share is set by their outside options: someone whose neighbours have few other "
            "partners can drive a hard bargain, and in the patient limit the shares follow "
            "from counting how many neighbours each group of rivals has to share.",
    rule=NetworkBargainingRule(**_R),
    variants={
        "weighted_links": NetworkBargainingRule(**_R, probabilities="weights"),
        "fixed_link_probability": NetworkBargainingRule(**_R, probabilities="fixed"),
    },
    substrates=("static",),
    params=(
        p("delta", "delta", "discount factor per period", 0.99,
          "0.99, patient players, close to the limit of Theorems 2-4", upper=1.0),
        p("tolerance", "tol", "stop once no payoff changes by more than this in an iteration",
          1e-12, "rounding level", upper=1.0),
        p("link_probability", "p", "selection probability of every link when they are fixed "
          "(the rest of the time nobody is matched)", 0.2,
          "1/5, the value Example 1 keeps for g2", origin="source", upper=1.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1257/aer.101.5.2042",
        implemented_from="M. Manea, 'Bargaining in stationary networks', Amer. Econ. Rev. 101 "
                         "(2011) 2042-2080",
        url="https://hdl.handle.net/1721.1/73022",
        read="full",
        locations="Section I (the game), Section II (Theorem 1, Eq. 2, Lemma 2, the agreement "
                  "network, Proposition 1), Section III (Theorem 2, Proposition 2, Lemma 1, "
                  "Example 1 with networks g1 and g2), Section IV (mutually estranged sets, "
                  "Theorem 3, Corollary 1, the algorithm of Definition 1, Theorem 4, "
                  "Proposition 3, Remark 4, Example 2), Section V (Theorem 5, Example 3, "
                  "Example 4), Section VI (buyer-seller networks, Corollary 2), Appendix "
                  "(Lemma 6)",
        substitute=False,
        notes="Read from MIT's open-access copy, which the repository labels the final published "
              "article, through a page reader (the site answers scripted downloads with a bot "
              "check); the figures did not come through, so the links of g1 are reconstructed "
              "from the text and checked against its closed forms, and Examples 2-3 (g3-g5) are "
              "not reproduced. Example 1's g2 formulas hold only with g1's probability 1/5 kept "
              "on g2's four links (REGISTRY_ISSUES 39.B). Section VII (entry, Theorem 7) is not "
              "implemented.",
    ),
    analytic=("example1_g1_payoffs", "example1_g2_payoffs", "example1_g2_threshold",
              "theorem3_bounds"),
    verification=(
        _T + "test_example_1_closed_forms",
        _T + "test_example_1_g2_agreement_network_changes_at_the_threshold",
        _T + "test_example_1_limit_payoffs_and_algorithm_steps",
        _T + "test_payoffs_solve_the_fixed_point_and_converge_to_the_limit",
        _T + "test_limit_does_not_depend_on_selection_probabilities",
        _T + "test_equitable_networks_of_theorem_5",
        _T + "test_buyer_seller_networks_and_corollary_2",
        _T + "test_proposition_2_and_theorem_3_bounds",
    ),
)

BARGAINING_SPECS = (BARGAINING,)
