"""Specification of Gale and Shapley's deferred acceptance of batch B03
(PM-405, engine E1).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import DeferredAcceptanceRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b03_matching.py::"
_R = {"applicants_param": "n", "colleges_param": "m", "quota_param": "q"}

MATCHING = ModelSpec(
    id="PM-405", name="Deferred acceptance", engine="E1",
    summary="Applicants apply to their favourite college; each college keeps its best applicants up to "
            "its quota on a waiting list and turns the rest away, who then apply to their next choice. "
            "When nobody is left to apply, the waiting lists are admitted. No applicant and college are "
            "then left who would both rather be together, and every applicant does at least as well as "
            "under any other such stable assignment.",
    rule=DeferredAcceptanceRule(**_R),
    variants={"colleges-propose": DeferredAcceptanceRule(**_R, proposers="colleges"),
              "example-1": DeferredAcceptanceRule(**_R, preferences="example-1"),
              "example-1-women-propose": DeferredAcceptanceRule(**_R, preferences="example-1",
                                                                proposers="colleges"),
              "ten-stage-example": DeferredAcceptanceRule(**_R, preferences="ten-stage-example")},
    substrates=("none",),
    params=(
        ParamSpec(name="n", symbol="n", meaning="number of applicants (random preferences only)", lower=1.0,
                  default=50.0, default_origin="chosen", default_reason="the source gives no numbers"),
        ParamSpec(name="m", symbol="m", meaning="number of colleges (random preferences only)", lower=1.0,
                  default=50.0, default_origin="chosen", default_reason="the source gives no numbers"),
        ParamSpec(name="q", symbol="q", meaning="quota of every college (random preferences only)", lower=1.0,
                  default=1.0, default_origin="chosen",
                  default_reason="quota 1 is the source's marriage problem"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1080/00029890.1962.11989827",
        implemented_from="D. Gale, L. S. Shapley, 'College admissions and the stability of marriage', "
                         "Amer. Math. Monthly 69(1), 9-15 (1962) (a JSTOR download of the published pages, "
                         "stable URL as printed on its cover page; all read)",
        url="https://www.jstor.org/stable/2312726",
        read="full",
        locations="Section 2 (stability), Section 3 (Example 1, Theorem 1, the procedure, the n^2 - 2n + 2 "
                  "bound, the ten-iteration example, unequal numbers), Section 4 (quotas and waiting "
                  "lists), Section 5 (Theorem 2, the college-optimal inverted procedure)",
        notes="Random preferences are complete, independent uniform orders with no unacceptable "
              "partners and the same quota for every college (the source allows incomplete lists and "
              "different quotas). Example 2 of the source is not included (its ranking matrix is "
              "not legible in the read copy). With colleges proposing, each college bids for as "
              "many of its next choices as it has places left.",
    ),
    verification=(
        _T + "test_example_1_men_and_women_optimal_marriages",
        _T + "test_the_ten_iteration_example_takes_ten_stages",
        _T + "test_assignments_are_stable_with_quotas_and_unequal_numbers",
        _T + "test_proposers_get_their_best_stable_partner",
    ),
)

MATCHING_SPECS = (MATCHING,)
