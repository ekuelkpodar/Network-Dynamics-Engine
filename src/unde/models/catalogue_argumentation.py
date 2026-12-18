"""Specification of Dung's argumentation frameworks of batch B04 (PM-563,
engine E2).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ArgumentationRule, ModelSpec, SourceRef

_T = "tests/verification/test_b04_argumentation.py::"

ARGUMENTATION = ModelSpec(
    id="PM-563", name="Abstract argumentation (grounded labelling)", engine="E2",
    summary="Arguments attack one another. An argument is acceptable if every argument attacking it is "
            "itself attacked by arguments already accepted. Starting from nothing and accepting, round "
            "by round, every argument the accepted set defends, the accepted set grows to the grounded "
            "extension: what a sceptical reasoner believes. The rest are defeated (attacked by an "
            "accepted argument) or left undecided.",
    rule=ArgumentationRule(),
    variants={"pollock": ArgumentationRule(semantics="pollock")},
    params=(),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/0004-3702(94)00041-x",
        implemented_from="P. M. Dung, 'On the acceptability of arguments and its fundamental role in "
                         "nonmonotonic reasoning, logic programming and n-person games', Artificial "
                         "Intelligence 77, 321-357 (1995), a copy of the published article on a Texas A&M "
                         "course page (all pages read)",
        url="https://doi.org/10.1016/0004-3702(94)00041-x",
        read="full",
        locations="Definitions 2, 5-7, 13, 16, 20, 23, 29, 31-32; Lemmas 10, 14, 15, 18, 19, 24, 45, 46; "
                  "Theorems 25, 30, 33, 39, 47; Examples 3, 9, 21, 22",
        notes="Only the grounded semantics (and Pollock's levels) are run step by step; preferred, "
              "complete and stable extensions are enumerated exhaustively by the analytic functions for "
              "small frameworks. Self-attacks are given by the initial values, as the network type drops "
              "self-loops. 'Indirectly defends' is read with chains of length 2 or more. Section 4's "
              "logic-programming translations and the marriage problem with same-sex couples are not "
              "included.",
    ),
    analytic=("af_characteristic", "af_grounded_extension", "af_complete_extensions",
              "af_preferred_extensions", "af_stable_extensions", "af_admissible", "af_conflict_free",
              "af_pollock_levels", "af_well_founded", "af_uncontroversial", "stable_marriage_af"),
    verification=(
        _T + "test_examples_of_the_source",
        _T + "test_engine_iterates_the_characteristic_function",
        _T + "test_grounded_is_the_least_complete_extension",
        _T + "test_well_founded_frameworks_have_one_extension",
        _T + "test_uncontroversial_frameworks_are_coherent_and_relatively_grounded",
        _T + "test_pollock_levels_sandwich_the_grounded_extension",
        _T + "test_stable_marriages_are_stable_extensions",
    ),
)

ARGUMENTATION_SPECS = (ARGUMENTATION,)
