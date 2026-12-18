"""Specification of trust and distrust propagation of batch B05 (PM-510,
engine E3).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, SourceRef, TrustDistrustRule

_T = "tests/verification/test_b05_trust_distrust.py::"
_E = "Table 3: e* = (0.4, 0.4, 0.1, 0.1), the best overall weights (Sec. 5.1.1)"
_R: dict[str, Any] = {"direct_param": "a_direct", "cocitation_param": "a_cocitation",
                      "transpose_param": "a_transpose", "coupling_param": "a_coupling", "steps_param": "K",
                      "gamma_param": "gamma", "distrust_param": "distrust", "trials_param": "trials"}

TRUST_DISTRUST = ModelSpec(
    id="PM-510", name="Trust and distrust propagation", engine="E3",
    summary="People state that they trust or distrust a few others. Trust passes along chains, between "
            "people who trust the same others, and backwards along links; distrust either stops after one "
            "step or spreads like negative trust. Hidden judgments are then predicted back from what "
            "spread, to see which scheme guesses best.",
    rule=TrustDistrustRule(**_R),
    variants={"trust-only": TrustDistrustRule(**_R, propagation="trust-only"),
              "propagated": TrustDistrustRule(**_R, propagation="propagated"),
              "wlc": TrustDistrustRule(**_R, iteration="wlc")},
    params=(
        ParamSpec(name="a_direct", symbol="alpha_1", meaning="weight of direct propagation (B)", lower=0.0,
                  default=0.4, default_origin="source", default_reason=_E),
        ParamSpec(name="a_cocitation", symbol="alpha_2", meaning="weight of co-citation (B^T B)", lower=0.0,
                  default=0.4, default_origin="source", default_reason=_E),
        ParamSpec(name="a_transpose", symbol="alpha_3", meaning="weight of transpose trust (B^T)", lower=0.0,
                  default=0.1, default_origin="source", default_reason=_E),
        ParamSpec(name="a_coupling", symbol="alpha_4", meaning="weight of trust coupling (B B^T)", lower=0.0,
                  default=0.1, default_origin="source", default_reason=_E),
        ParamSpec(name="K", symbol="K", meaning="number of propagation steps", lower=1, default=20,
                  default_origin="source", default_reason="Table 3 (K = 20)"),
        ParamSpec(name="gamma", symbol="gamma", meaning="discount per step in the weighted linear "
                                                        "combination (variant 'wlc' only)",
                  lower=0.0, default=0.5, default_origin="source",
                  default_reason="Table 3 (WLC with gamma = 0.5 and 0.9)"),
        ParamSpec(name="distrust", symbol="p_D", meaning="chance that a link is distrust, on a network "
                                                         "without negative link weights",
                  lower=0.0, upper=1.0, default=0.1471, default_origin="source",
                  default_reason="Sec. 4.2: 85.29% of the Epinions judgments are trust"),
        ParamSpec(name="trials", symbol="m", meaning="judgments masked and predicted back, one at a time",
                  lower=1, default=200, default_origin="chosen",
                  default_reason="the source masks 3,250 of 841,372 judgments; 200 keeps a run short"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/988672.988727",
        implemented_from="R. Guha, R. Kumar, P. Raghavan and A. Tomkins, 'Propagation of trust and "
                         "distrust', WWW 2004, the copy in the conference's online proceedings (read in full)",
        url="https://doi.org/10.1145/988672.988727",
        read="full",
        locations="Sec. 3.1 (Table 2, C_(B,alpha)); Sec. 3.2.1 (three distrust models); Sec. 3.2.2 (EIG, "
                  "WLC); Sec. 3.2.3 (global, local, majority rounding; Fig. 2); Sec. 5 (cross-validation, "
                  "Tables 3-4)",
        notes="The Epinions network is not bundled, so its numbers are not reproduced; on a network "
              "without signs each link is distrust with the Epinions share. Ties in F are split evenly in "
              "the roundings (the source does not say how it breaks them). The additive distrust variant "
              "of Sec. 3.3 (m'_ij = exp(m_ij)) is not built: the source does not say which matrix M it "
              "transforms.",
    ),
    analytic=("gk_combined", "gk_final_beliefs", "gk_round_top", "gk_round_majority"),
    verification=(
        _T + "test_atomic_propagations",
        _T + "test_engine_matches_the_full_matrices",
        _T + "test_majority_rounding_of_figure_2",
        _T + "test_distrust_helps_on_a_balanced_network",
    ),
)

TRUST_DISTRUST_SPECS = (TRUST_DISTRUST,)
