"""Specification of Eyal and Sirer's selfish mining (PM-428, engine E1),
built from the authors' Financial Cryptography 2014 paper with the registry
owner's approval.  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, SelfishMiningRule, SourceRef

_T = "tests/verification/test_b03_selfish_mining.py::"
_R: dict[str, Any] = {"power_param": "alpha", "tie_param": "gamma"}

SELFISH_MINING = ModelSpec(
    id="PM-428", name="Selfish mining", engine="E1",
    summary="A group of miners in a blockchain keeps the blocks it finds secret and releases them only to "
            "overtake the public chain, so honest miners waste work on blocks that get thrown away. Above "
            "a threshold size the group earns more than its share of the computing power, which makes "
            "joining it attractive.",
    rule=SelfishMiningRule(**_R),
    substrates=("none",),
    variants={"honest": SelfishMiningRule(**_R, strategy="honest")},
    params=(
        ParamSpec(name="alpha", symbol="alpha", meaning="the pool's share of the mining power", lower=0.0,
                  upper=0.5, default=0.3, default_origin="chosen",
                  default_reason="the source plots pool sizes from 0 to 0.5 (Fig. 2); 0.3 is above the "
                                 "threshold of 1/4 for the default gamma"),
        ParamSpec(name="gamma", symbol="gamma", meaning="share of honest miners that mine on the pool's "
                                                        "block when two branches of length one compete",
                  lower=0.0, upper=1.0, default=0.5, default_origin="source",
                  default_reason="the value the source's proposed fix gives (Sec. 6), threshold 1/4"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/3212998",
        implemented_from="I. Eyal and E. G. Sirer, 'Majority is not enough: Bitcoin mining is vulnerable', "
                         "arXiv 1311.0243v5, the authors' Financial Cryptography 2014 paper (read in full)",
        url="https://arxiv.org/pdf/1311.0243",
        read="full",
        locations="Sec. 3 (model, Algorithm 1); Sec. 4 (state machine Fig. 1, Eqs. 1-9, Observations 1-2, "
                  "Figs. 2-3); Sec. 6 (random tie-breaking, gamma = 1/2)",
        notes="The registry cites the Communications of the ACM article of 2018, which could not be read. "
              "Ekue, the registry owner, approved building the model from the same authors' 2014 paper on "
              "2026-12-18. Each step is one mining event; the engine tracks the blocks of Algorithm 1 "
              "rather than the analysis's revenue cases, so agreement with Eq. 8 is a check, not a copy.",
    ),
    analytic=("sm_state_probabilities", "sm_revenue_rates", "sm_relative_revenue", "sm_threshold"),
    verification=(
        _T + "test_state_probabilities_and_revenue_agree",
        _T + "test_thresholds_of_observation_one",
        _T + "test_revenue_slope_above_threshold",
        _T + "test_engine_matches_equation_eight",
        _T + "test_honest_pool_earns_its_share",
    ),
)

SELFISH_SPECS = (SELFISH_MINING,)
