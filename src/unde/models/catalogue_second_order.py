"""Specification of Ren and Atkins's second-order consensus of batch B05
(PM-431, engine E3).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, SecondOrderConsensusRule, SourceRef

_T = "tests/verification/test_b05_second_order.py::"
_R: dict[str, Any] = {"gamma_param": "gamma", "damping_param": "alpha", "dt_param": "dt"}

SECOND_ORDER = ModelSpec(
    id="PM-431", name="Second-order consensus", engine="E3",
    summary="Vehicles steer by their accelerations, using only the positions and velocities of the "
            "vehicles they can hear. They come to move together at a common velocity, but only if "
            "someone's information reaches everyone and the velocity term weighs enough: extra links "
            "can make the group unstable.",
    rule=SecondOrderConsensusRule(**_R),
    params=(
        ParamSpec(name="gamma", symbol="gamma", meaning="weight of the velocity differences against the "
                                                        "position differences", lower=0.0, default=1.0,
                  default_origin="source", default_reason="the value of the source's examples (Sec. 4)"),
        ParamSpec(name="alpha", symbol="alpha", meaning="damping of each vehicle's own velocity (0: protocol "
                                                        "(4); positive: protocol (12), which stops the group)",
                  lower=0.0, default=0.0, default_origin="source",
                  default_reason="protocol (4), the source's main protocol"),
        ParamSpec(name="dt", symbol="dt", meaning="time between recorded states (the flow is exact)",
                  lower=0.0, default=0.05, default_origin="chosen",
                  default_reason="fine enough to draw the curves of the source's figures"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1002/rnc.1147",
        implemented_from="W. Ren and E. M. Atkins, 'Distributed multi-vehicle coordinated control via local "
                         "information exchange', Int. J. Robust Nonlinear Control (2007), the first author's "
                         "reprint of the article (32 pages, read in full)",
        url="https://intra.ece.ucr.edu/~ren/papers/reprints/IJRNC07_reprint.pdf",
        read="full",
        locations="Sec. 3 (protocols (2) and (4)); Sec. 4 (Eqs. 5-13, Lemmas 4.1-4.6, Theorems 4.1-4.3, "
                  "Cases 1-5, Figs. 2-12)",
        notes="The engine integrates protocols (4) and (12) on fixed networks with unit weights. Switching "
              "topologies (Sec. 5) and the formation examples of Sec. 6 are not built.",
    ),
    analytic=("ra_matrix_l", "ra_matrix_g", "ra_eigenvalues", "ra_gamma_bound", "ra_left_vector",
              "ra_reaches_consensus", "ra_limit"),
    verification=(
        _T + "test_eigenvalues_of_g_follow_equation_eight",
        _T + "test_figure_ten_needs_large_gamma",
        _T + "test_leader_follower_converges_for_any_gamma",
        _T + "test_consensus_values_of_lemmas",
        _T + "test_no_spanning_tree_no_consensus",
    ),
)

SECOND_ORDER_SPECS = (SECOND_ORDER,)
