"""Specification of Abreu and Brunnermeier's bubbles and crashes of batch
B04 (PM-518, engine E2).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import BubbleRidingRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b04_bubbles.py::"
_R: dict[str, Any] = {"hazard_param": "lam", "window_param": "eta", "absorption_param": "kappa",
                      "growth_param": "g", "rate_param": "r", "horizon_param": "tau_bar", "agents_param": "N"}
_NONE = "the source states its results for any values and gives no numbers"

BUBBLES = ModelSpec(
    id="PM-518", name="Sequential-awareness bubble", engine="E2",
    summary="A price runs ahead of its true value. Professional traders notice this one after another, "
            "each not knowing how many noticed before. Selling early forgoes the bubble's growth; selling "
            "late means being caught in the crash, which comes only once enough of them have sold. In "
            "equilibrium each rides the bubble for a while after noticing it, so it can last long after "
            "everyone knows the price is too high.",
    rule=BubbleRidingRule(**_R),
    substrates=("none",),
    variants={"immediate": BubbleRidingRule(**_R, strategy="immediate"),
              "hold": BubbleRidingRule(**_R, strategy="hold")},
    params=(
        ParamSpec(name="lam", symbol="lambda", meaning="rate of the exponential law of the bubble's start t0",
                  lower=0.0, default=0.01, default_origin="chosen", default_reason=_NONE),
        ParamSpec(name="eta", symbol="eta", meaning="awareness window: time over which all arbitrageurs "
                                                    "become aware of the bubble", lower=0.0, default=60.0,
                  default_origin="chosen", default_reason=_NONE + "; with the other defaults the crash is "
                                                                  "endogenous (Proposition 3)"),
        ParamSpec(name="kappa", symbol="kappa", meaning="share of arbitrageurs whose selling bursts the bubble",
                  lower=0.0, upper=1.0, default=0.3, default_origin="chosen", default_reason=_NONE),
        ParamSpec(name="g", symbol="g", meaning="growth rate of the price", lower=0.0, default=0.03,
                  default_origin="chosen", default_reason=_NONE),
        ParamSpec(name="r", symbol="r", meaning="risk-free rate, the growth rate of fundamentals", lower=0.0,
                  default=0.01, default_origin="chosen", default_reason=_NONE),
        ParamSpec(name="tau_bar", symbol="tau_bar", meaning="time after t0 at which the bubble bursts "
                                                            "anyway, at its largest size", lower=0.0,
                  default=150.0, default_origin="chosen", default_reason=_NONE),
        ParamSpec(name="N", symbol="N", meaning="number of arbitrageurs (the source has a continuum)",
                  lower=1.0, upper=1_000_000.0, default=1000.0, default_origin="chosen",
                  default_reason="enough agents that the crash time is within eta / N of the continuum's"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1111/1468-0262.00393",
        implemented_from="D. Abreu and M. K. Brunnermeier, 'Bubbles and crashes', LSE Financial Markets Group "
                         "Discussion Paper 401 (February 2002, the Econometrica version of November 2001), the "
                         "authors' working paper of the Econometrica 71, 173-204 (2003) article (all 42 pages "
                         "read; the text layer uses shifted fonts, so formulas of Secs. 3-5 were read from "
                         "page images)",
        url="https://doi.org/10.1111/1468-0262.00393",
        read="full",
        locations="Sec. 3.1 (price path, sequential awareness, Figs. 1-2); Sec. 4 (Lemmas 1-2, 6, 8, "
                  "Corollaries 1-2, Proposition 1); Sec. 5 (backward iteration, Propositions 2-4, Figs. 3-4); "
                  "Secs. 6-7 (public events, price drops, Propositions 5-6); Appendix A",
        notes="Read from the authors' discussion paper; the registry cites the Econometrica article. The "
              "engine plays the equilibrium strategies of Propositions 2 and 3 (or the 'immediate' and "
              "'hold' benchmarks) with N arbitrageurs in place of the continuum; it does not solve for "
              "equilibrium itself. The public events and price drops of Secs. 6-7 are not included.",
    ),
    analytic=("ab_beta", "ab_beta_inverse", "ab_hazard", "ab_equilibrium", "ab_backward_iteration"),
    verification=(
        _T + "test_propositions_two_and_three",
        _T + "test_backward_iteration_converges_to_the_equilibrium",
        _T + "test_engine_crashes_when_the_propositions_say",
        _T + "test_immediate_selling_and_holding_benchmarks",
        _T + "test_bubble_grows_with_dispersion_and_absorption",
    ),
)

BUBBLE_SPECS = (BUBBLES,)
