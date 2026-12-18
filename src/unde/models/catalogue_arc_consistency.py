"""Specification of Mackworth's arc consistency of batch B04 (PM-430,
engine E2).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ArcConsistencyRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b04_arc_consistency.py::"
_R: dict[str, Any] = {"values_param": "K", "unary_param": "p"}

ARC_CONSISTENCY = ModelSpec(
    id="PM-430", name="Constraint propagation (arc consistency)", engine="E2",
    summary="Each node is a variable that can take one of a few values, and each link a constraint "
            "between two variables. A value is deleted when no value left at a neighbour fits with it; "
            "each deletion can make values at other neighbours lose their last partner, so deletions "
            "spread through the network until every remaining value has a partner across every link. "
            "This prunes a search before it starts.",
    rule=ArcConsistencyRule(**_R),
    variants={"ac1": ArcConsistencyRule(**_R, algorithm="ac1"),
              "less-than": ArcConsistencyRule(**_R, constraint="less-than"),
              "less-than-ac1": ArcConsistencyRule(**_R, constraint="less-than", algorithm="ac1")},
    params=(
        ParamSpec(name="K", symbol="K", meaning="values in each variable's domain", lower=1.0, upper=1000.0,
                  default=3.0, default_origin="chosen",
                  default_reason="three colours, as in the source's 3-colourability example (Sec. 7.4)"),
        ParamSpec(name="p", symbol="p", meaning="probability that a value passes its unary predicate",
                  lower=0.0, upper=1.0, default=0.6, default_origin="chosen",
                  default_reason="the source gives no unary predicates in numbers; some values are "
                                 "removed so that propagation has something to start from"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/0004-3702(77)90007-8",
        implemented_from="A. K. Mackworth, 'Consistency in networks of relations', Artificial "
                         "Intelligence 8, 99-118 (1977), the scan of the published article on the "
                         "author's web site (all pages read)",
        url="https://doi.org/10.1016/0004-3702(77)90007-8",
        read="full",
        locations="Node, arc and path consistency (Sec. 4); NC-1, REVISE, AC-1, AC-2, AC-3 (Secs. 5-6); "
                  "relation matrices, 5-queens Figs. 3-4, Eq. (7.1), minimal network and 3-colouring "
                  "(Sec. 7.1-7.4); PC-1, REVISE and RELATED PATHS, PC-2 (Sec. 7.5); Sec. 8",
        notes="The engine runs AC-1 and AC-3 on two families of binary constraints (not-equal and "
              "strict ordering) with random unary predicates; AC-2, PC-1 and PC-2 are in the analytic "
              "functions for small networks given by relation matrices. The network of Fig. 1 is not "
              "legible in the scan, so only its stated arc and path inconsistencies are checked.",
    ),
    analytic=("csp_revise", "csp_ac1", "csp_ac2", "csp_ac3", "csp_arc_consistent", "csp_pc1", "csp_pc2",
              "csp_relations", "csp_solutions", "csp_queens"),
    verification=(
        _T + "test_fig1_inconsistencies_and_revise",
        _T + "test_engine_ac1_and_ac3_reach_the_same_arc_consistent_domains",
        _T + "test_ac2_ac3_and_ac1_agree_and_keep_every_solution",
        _T + "test_five_queens_relations_of_figs_3_and_4",
        _T + "test_path_consistency_pc1_pc2_and_the_theorem",
        _T + "test_three_colouring_needs_more_than_arc_consistency",
    ),
)

ARC_CONSISTENCY_SPECS = (ARC_CONSISTENCY,)
