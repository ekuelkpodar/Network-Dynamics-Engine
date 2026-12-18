"""Specification of Furfine's sequential default simulation of batch B04
(PM-419, engine E2).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, SequentialDefaultRule, SourceRef

_T = "tests/verification/test_b04_furfine.py::"
_R: dict[str, Any] = {"loss_param": "theta", "capital_param": "kappa"}

FURFINE = ModelSpec(
    id="PM-419", name="Sequential default algorithm (Furfine)", engine="E2",
    summary="Banks lend to each other overnight. One bank fails, and each of its lenders loses a share of "
            "what it lent. A lender whose loss is greater than its capital fails too, which hits its own "
            "lenders in the next round. Rounds go on until no further bank fails; the question is how far "
            "the failure of a big borrower spreads.",
    rule=SequentialDefaultRule(**_R),
    variants={"second": SequentialDefaultRule(**_R, scenario="second"),
              "tenth": SequentialDefaultRule(**_R, scenario="tenth"),
              "top-two": SequentialDefaultRule(**_R, scenario="top-two")},
    params=(
        ParamSpec(name="theta", symbol="theta", meaning="loss rate: share of a loan lost when the borrower fails",
                  lower=0.0, upper=1.0, default=0.4, default_origin="source",
                  default_reason="Sec. 2: losses on the assets of a failing bank 'are around 40%' (James "
                                 "1991); the other case studied is 5%"),
        ParamSpec(name="kappa", symbol="kappa", meaning="a bank's capital as a multiple of what it has lent "
                                                        "to other banks", lower=0.0, default=0.25,
                  default_origin="chosen",
                  default_reason="the source uses each bank's tier 1 capital from its call report, not a rule; "
                                 "a quarter makes a bank that lends to four banks equally fail only when one "
                                 "of them fails at a 100% loss rate"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1353/mcb.2003.0004",
        implemented_from="C. H. Furfine, 'Interbank exposures: quantifying the risk of contagion', BIS "
                         "Working Papers No. 70 (June 1999), the author's working paper of the J. Money "
                         "Credit Bank. 35, 111-128 (2003) article (all pages read)",
        url="https://doi.org/10.1353/mcb.2003.0004",
        read="full",
        locations="Sec. 2 (exposures, Tables 1-2, the 40% and 5% loss rates and the worked example), Sec. 3 "
                  "(failure scenarios, rounds of failures, Figs. 1-3), Sec. 4",
        notes="Read from the author's BIS working paper; the registry cites the journal article. The "
              "source runs the rules on Fedwire federal funds data for February-March 1998, which is not "
              "public; the engine draws loans on the given network and sets capital in proportion to "
              "lending. A bank's loss counts its loans to every bank failed so far (the source does not "
              "say whether losses add up across rounds).",
    ),
    analytic=("furfine_rounds", "furfine_significance", "furfine_failures_by_loss_rate"),
    verification=(
        _T + "test_worked_example_of_section_two",
        _T + "test_rounds_on_a_hand_worked_network",
        _T + "test_failures_grow_with_the_loss_rate",
        _T + "test_engine_matches_the_rounds",
        _T + "test_scenarios_pick_the_largest_borrowers",
    ),
)

FURFINE_SPECS = (FURFINE,)
