"""Specification of the fashion-cycle model (PM-356, engine E12; registry batch
B16, built with batch B15).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import FashionPreferenceRule, ModelSpec, SourceRef
from ._b15 import p, wiring

_T = "tests/verification/test_b16_fashion.py::"
_R = wiring("base", "preferred", "abandon", "preference", "trait", "population")

FASHION = ModelSpec(
    id="PM-356", name="Fashion cycle model", engine="E12",
    summary="People copy each other's tastes as well as each other's choices. Someone who "
            "likes a new style is quick to pick it up from others, while someone who has it "
            "without liking it drops it on meeting people who have neither. Because the "
            "liking itself is copied and slowly fades, a new style can spread fast among "
            "fans and then vanish: a fashion cycle, with no status games or chance needed.",
    rule=FashionPreferenceRule(**_R),
    variants={"ode": FashionPreferenceRule(**_R, solver="ode")},
    substrates=("none",),
    params=(
        p("base", "u", "probability of copying a feature in an ordinary encounter", 0.1,
          "0.1, the source's Fig. 2B", origin="source", lower=0.0, upper=1.0),
        p("preferred", "w", "copying probability when the observer has the preference and "
          "the model the trait", 0.3, "0.3, the source's Fig. 2B", origin="source",
          lower=0.0, upper=1.0),
        p("abandon", "v", "copying probability when a trait-only observer meets someone "
          "with neither (abandoning the trait)", 0.15, "0.15, the source's Fig. 2B",
          origin="source", lower=0.0, upper=1.0),
        p("preference", "g(0)", "initial frequency of the preference", 0.75,
          "0.75, the source's Fig. 2B", origin="source", lower=0.0, upper=1.0),
        p("trait", "f(0)", "initial frequency of the trait (held by preferrers)", 0.05,
          "0.05, the source's Fig. 2B", origin="source", lower=0.0, upper=1.0),
        p("population", "N", "number of individuals (agent simulation)", 10000.0,
          "ten thousand, close to the equations", lower=2.0, upper=1e8),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1371/journal.pone.0032541",
        implemented_from="A. Acerbi, S. Ghirlanda and M. Enquist, 'The logic of fashion "
                         "cycles', PLoS ONE 7 (2012) e32541",
        url="https://doi.org/10.1371/journal.pone.0032541",
        read="sections",
        locations="Introduction, Methods: Model 1 (Eqs. 1-8, Fig. 2)",
        substitute=False,
        notes="Read from the PLOS article PDF (open access). Only Model 1 (one trait and its "
              "preference) is built; Model 2 (many traits, power laws, the rise-fall "
              "correlation), the status and neutral comparison models and Model S1 are not. "
              "The individual copying rule is reconstructed from the text and reproduces "
              "Eqs. 1-4. The Fig. 2A threshold formula is garbled in the text and is not "
              "checked (REGISTRY_ISSUES 40.C).",
    ),
    verification=(
        _T + "test_equations_conserve_population_and_give_eqs_5_and_6",
        _T + "test_preference_never_increases",
        _T + "test_fig_2b_fashion_cycle",
        _T + "test_agents_follow_equations_1_to_4",
        _T + "test_low_preference_gives_no_cycle",
    ),
)

FASHION_SPECS = (FASHION,)
