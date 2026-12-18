"""Specification of W-MSR resilient consensus of batch B03 (PM-493, engine
E1).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, ResilientConsensusRule, SourceRef

_T = "tests/verification/test_b03_resilient.py::"
_R: dict[str, Any] = {"trim_param": "F", "adversaries_param": "k", "drift_param": "drift", "drop_param": "drop"}

RESILIENT = ModelSpec(
    id="PM-493", name="Resilient consensus", engine="E1",
    summary="Nodes repeatedly average their neighbours' values, but first throw away up to F values "
            "above and F below their own. A few malicious nodes then cannot drag the others outside "
            "the range of honest starting values, and the honest nodes still agree, provided the "
            "network is robust enough: every pair of groups must contain enough nodes with enough "
            "neighbours outside their group.",
    rule=ResilientConsensusRule(**_R),
    variants={"lcp": ResilientConsensusRule(**_R, update="lcp"),
              "constant-attack": ResilientConsensusRule(**_R, attack="constant"),
              "random-adversaries": ResilientConsensusRule(**_R, placement="random")},
    params=(
        ParamSpec(name="F", symbol="F", meaning="values discarded above and below (W-MSR parameter)",
                  lower=0.0, default=1.0, default_origin="source", default_reason="F = 1 (Section VI)"),
        ParamSpec(name="k", symbol="k", meaning="number of malicious nodes", lower=0.0, default=1.0,
                  default_origin="source", default_reason="one malicious node (Section VI)"),
        ParamSpec(name="drift", symbol="δ", meaning="increase of a ramping malicious node's value per step",
                  default=0.01, default_origin="chosen",
                  default_reason="the source's attacker drives values upward; its rule is not given"),
        ParamSpec(name="drop", symbol="p", meaning="chance that an edge is missing in a step not divisible "
                  "by 10 (time-varying network)", lower=0.0, upper=1.0, default=0.0, default_origin="source",
                  default_reason="time-invariant network; p = 0.5 in the time-varying example"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/jsac.2013.130413",
        implemented_from="H. J. LeBlanc, H. Zhang, X. Koutsoukos, S. Sundaram, 'Resilient asymptotic "
                         "consensus in robust networks', IEEE J. Sel. Areas Commun. 31(4), 766-781 (2013) "
                         "(authors' copy of the article, all pages read)",
        url="https://engineering.purdue.edu/~sundara2/papers/journals/JSAC_robust_consensus.pdf",
        read="full",
        locations="Section III-A (W-MSR), Section IV (Proposition 1, Definitions 8-13), Section V "
                  "(Theorems 1 and 2, Proposition 2), Section VI (simulation, weights, time-varying "
                  "edges), Section VII-A (Theorem 5, preferential attachment), Lemma 4",
        notes="Malicious nodes either ramp their value up by a fixed amount per step or stay constant "
              "(the source lets them do anything). Initial values are uniform on [0, 1]; the 14-node "
              "network of the source's Fig. 6 is not reproduced (its picture is not legible), so "
              "robust networks are built by the source's Theorem 5 construction instead.",
    ),
    verification=(
        _T + "test_connectivity_is_not_enough",
        _T + "test_wmsr_resists_malicious_nodes_on_robust_networks",
        _T + "test_networks_that_are_not_robust_can_be_blocked",
        _T + "test_2f_robust_is_not_enough_for_f_local",
        _T + "test_time_varying_network_only_slows_consensus",
    ),
)

RESILIENT_SPECS = (RESILIENT,)
