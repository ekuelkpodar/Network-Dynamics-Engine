"""Specification of the market scoring rule of batch B05 (PM-347, engine
E3).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import MarketScoringRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b05_market_scoring.py::"
_R: dict[str, Any] = {"base_param": "base", "liquidity_param": "b", "traders_param": "traders",
                      "accuracy_param": "accuracy"}

MARKET_SCORING = ModelSpec(
    id="PM-347", name="Market scoring rule", engine="E3",
    summary="An automated market maker keeps a probability for every combination of some yes-or-no "
            "questions. Traders arrive one by one, each moves the shared prices to their own belief, and "
            "each is paid by how much the move improved the forecast of what really happened. The "
            "patron's total cost depends only on the first and last prices.",
    rule=MarketScoringRule(**_R),
    variants={"quadratic": MarketScoringRule(**_R, scoring="quadratic")},
    substrates=("none",),
    params=(
        ParamSpec(name="base", symbol="N", meaning="binary base variables (2^N combined events)", lower=1,
                  upper=12, default=3, default_origin="chosen",
                  default_reason="the source's rain on Monday, Tuesday and Wednesday example (p. 5)"),
        ParamSpec(name="b", symbol="b", meaning="liquidity: scale of the scoring rule", lower=0.0,
                  default=1.0, default_origin="chosen", default_reason="the source states no value; 1 "
                                                                       "sets the money unit"),
        ParamSpec(name="traders", symbol="T", meaning="number of reports", lower=1, default=100,
                  default_origin="chosen", default_reason="enough reports for the prices to settle"),
        ParamSpec(name="accuracy", symbol="q", meaning="chance that a trader's signal names the true event",
                  lower=0.0, upper=1.0, default=0.3, default_origin="chosen",
                  default_reason="the source has no trader model; weak signals that aggregate slowly"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.5750/jpm.v1i1.417",
        implemented_from="R. Hanson, 'Logarithmic market scoring rules for modular combinatorial "
                         "information aggregation', The Journal of Prediction Markets (2007), the journal's "
                         "PDF from the University of Buckingham Press (read in full)",
        url="https://doi.org/10.5750/jpm.v1i1.417",
        read="full",
        locations="Scoring rules (Eqs. 1-2, quadratic and logarithmic rules); Market scoring rules (payments "
                  "s_i(r_t) - s_i(r_(t-1)), Eqs. 3-7); Costs (entropy bound, combinatorial events); "
                  "Modularity (Theorems 1-2, Appendix)",
        notes="The trader model is chosen: the source has none. Each trader updates the current report "
              "by one private signal and reports its posterior, which a risk-neutral trader does under a "
              "proper scoring rule. The patron's initial report is a random distribution over the "
              "events. The quadratic rule's cost formula is not checked (the copy's text layer garbles "
              "it).",
    ),
    analytic=("msr_score", "msr_market_maker", "msr_inference", "msr_conditional_bet", "msr_entropy"),
    verification=(
        _T + "test_scoring_rules_are_proper",
        _T + "test_exponential_market_maker",
        _T + "test_costs_depend_on_first_and_last_reports",
        _T + "test_theorems_1_and_2",
        _T + "test_market_aggregates_the_signals",
    ),
)

MARKET_SCORING_SPECS = (MARKET_SCORING,)
