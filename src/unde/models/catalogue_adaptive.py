"""Specification of the adaptive-behaviour epidemic of batch B07 (PM-446,
engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import AdaptiveContactRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b07_adaptive.py::"
_B = "Results: the baseline flu-like calibration"
_R: dict[str, Any] = {f"{k}_param": k for k in ("b_s", "b_i", "gamma", "discount", "beta", "v", "horizon", "i0")}

ADAPTIVE = ModelSpec(
    id="PM-446", name="Adaptive-behaviour epidemic", engine="E4",
    summary="People value meeting others but also fear catching a disease. Each day susceptible people "
            "weigh the benefit of each contact against the current risk of infection over the next few "
            "days and cut back when the disease is common, while sick people also meet fewer people. "
            "The epidemic is smaller and flatter than a model with fixed contact rates predicts.",
    rule=AdaptiveContactRule(**_R),
    variants={"ex-ante": AdaptiveContactRule(**_R, ex_ante=True)},
    substrates=("none",),
    params=(
        ParamSpec(name="b_s", symbol="b_s", meaning="contact benefit of the healthy (susceptible and recovered)",
                  lower=0.0, default=10.0, default_origin="source", default_reason=_B),
        ParamSpec(name="b_i", symbol="b_i", meaning="contact benefit of the infected", lower=0.0, default=6.67,
                  default_origin="source", default_reason=_B),
        ParamSpec(name="gamma", symbol="gamma", meaning="exponent of the utility of contacts", lower=0.0,
                  default=0.25, default_origin="source", default_reason=_B),
        ParamSpec(name="discount", symbol="delta", meaning="daily discount factor", lower=0.0, upper=1.0,
                  default=0.99986, default_origin="source", default_reason=_B + " (5% a year)"),
        ParamSpec(name="beta", symbol="beta", meaning="chance that a contact with an infected person infects",
                  lower=0.0, default=0.0925, default_origin="source", default_reason=_B),
        ParamSpec(name="v", symbol="v", meaning="recovery rate", unit="per day", lower=0.0, default=0.1823,
                  default_origin="source", default_reason=_B),
        ParamSpec(name="horizon", symbol="tau", meaning="planning horizon of susceptibles", unit="days",
                  lower=0.0, upper=400.0, default=12.0, default_origin="source", default_reason=_B),
        ParamSpec(name="i0", symbol="I0", meaning="share infected on day 0", lower=0.0, upper=1.0,
                  default=1e-4, default_origin="chosen",
                  default_reason="the main text gives no initial condition; the outcomes barely change "
                                 "between 1e-5 and 1e-3"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1073/pnas.1011250108",
        implemented_from="E. P. Fenichel and 12 co-authors, 'Adaptive human behavior in epidemiological "
                         "models', PNAS (2011), a copy of the published article (main text read in full; "
                         "the SI was not read)",
        url="https://doi.org/10.1073/pnas.1011250108",
        read="full",
        locations="Eqs. 1-8; Results (baseline parameters, Figs. 1-2, the minimum contacts 3.65 and 2.49, "
                  "the 90% and 64% infected); Fig. 3 interventions are not built",
        notes="The source solved the model in Mathematica and gives no code or initial condition. Eq. 8 is "
              "printed with the full horizon tau for every day of the plan; the engine uses the days left "
              "in the plan, the reading that gives the source's 3.65 minimum contacts (3.63; the literal "
              "reading gives 3.17). The ex-ante variant is the classic model of Fig. 1 with c = b_s/2 in the "
              "same daily scheme. Interventions (Fig. 3) and the apparent-R0 estimation (SI) are not built.",
    ),
    analytic=("adaptive_utility", "adaptive_infection_probability", "adaptive_infected_value",
              "adaptive_susceptible_contacts"),
    verification=(
        _T + "test_static_choices_and_r0",
        _T + "test_eq_8_infected_value",
        _T + "test_choice_meets_the_bellman_equation",
        _T + "test_baseline_outbreak",
        _T + "test_infected_who_do_not_respond",
        _T + "test_planning_horizon_matters",
    ),
)

ADAPTIVE_SPECS = (ADAPTIVE,)
