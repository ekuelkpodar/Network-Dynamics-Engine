"""Specification of the 3-state approximate majority protocol of batch B03
(PM-429, engine E1).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ApproximateMajorityRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b03_majority.py::"

MAJORITY = ModelSpec(
    id="PM-429", name="Approximate majority", engine="E1",
    summary="Agents meet in random pairs. One that prefers x turns an undecided partner to x and an "
            "opponent who prefers y into an undecided one, and likewise for y. Undecided agents meet "
            "the larger camp more often, so the population settles on one value in time growing only "
            "like n log n interactions, and on the initial majority when its lead is not too small.",
    rule=ApproximateMajorityRule(agents_param="n", x_param="x0", y_param="y0", byzantine_param="z"),
    substrates=("none",),
    params=(
        ParamSpec(name="n", symbol="n", meaning="number of ordinary agents", lower=2.0, default=1000.0,
                  default_origin="chosen", default_reason="the source simulates 100 to 100,000 agents"),
        ParamSpec(name="x0", symbol="x_0", meaning="agents starting as x (the rest of the n not x or y start "
                  "blank)", lower=0.0, default=500.0, default_origin="source",
                  default_reason="half x and half y, the first starting configuration of Fig. 2"),
        ParamSpec(name="y0", symbol="y_0", meaning="agents starting as y", lower=0.0, default=500.0,
                  default_origin="source", default_reason="half x and half y (Fig. 2)"),
        ParamSpec(name="z", symbol="z", meaning="Byzantine agents (extra, always acting as y)", lower=0.0,
                  default=0.0, default_origin="source", default_reason="no Byzantine agents (Sections 3-6)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1007/s00446-008-0059-z",
        implemented_from="D. Angluin, J. Aspnes, D. Eisenstat, 'A simple population protocol for fast "
                         "robust approximate majority', Distrib. Comput. 21(2), 87-102 (2008) (author "
                         "manuscript of the journal article, all pages read)",
        url="https://people.cs.georgetown.edu/~cnewport/teaching/cosc844-spring17/pubs/pp-majority.pdf",
        read="full",
        locations="Section 3 (the transition table), Theorem 1 (O(n log n) interactions), Fig. 2 "
                  "(simulated parallel time, fits 3.03 log n and 2.55 log n), Theorem 2 (correct "
                  "majority for a lead of omega(sqrt(n) log n)), Section 7 (Byzantine agents)",
        notes="The population is well mixed and tracked by its counts. Byzantine agents always act as "
              "y initiators (the source allows them any behaviour). A run stops the first time all "
              "ordinary agents agree.",
    ),
    verification=(
        _T + "test_converges_in_order_n_log_n_interactions",
        _T + "test_follows_the_mean_field_limit_of_the_table",
        _T + "test_large_enough_majority_wins",
        _T + "test_tolerates_a_few_byzantine_agents",
    ),
)

MAJORITY_SPECS = (MAJORITY,)
