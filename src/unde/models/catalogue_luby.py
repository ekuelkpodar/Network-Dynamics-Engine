"""Specification of Luby's maximal independent set algorithms of batch B03
(PM-531, engine E1).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import LubyMISRule, ModelSpec, SourceRef

_T = "tests/verification/test_b03_luby.py::"

LUBY = ModelSpec(
    id="PM-531", name="Luby maximal independent set", engine="E1",
    summary="Every vertex of a network draws a random number and joins the independent set if its "
            "number beats all its neighbours'; the winners and their neighbours then drop out and the "
            "rest repeat. Each round removes a constant fraction of the remaining edges on average, so "
            "a maximal independent set is found in a number of rounds that grows like log n. The same "
            "idea works with only pairwise independent coins, which lets the randomness be removed.",
    rule=LubyMISRule(),
    variants={"B": LubyMISRule(algorithm="B"), "C": LubyMISRule(algorithm="C"),
              "D": LubyMISRule(algorithm="D")},
    params=(),
    source=SourceRef(
        registry_source="https://doi.org/10.1137/0215074",
        implemented_from="M. Luby, 'A simple parallel algorithm for the maximal independent set problem', "
                         "SIAM J. Comput. 15(4), 1036-1053 (1986) (copy of the article in a university "
                         "course's readings, all pages read)",
        url="https://doi.org/10.1137/0215074",
        read="full",
        locations="Section 3.1 (outline), 3.2 (Algorithm A), 3.3 (Algorithm B), 3.4 (Theorem 1, Lemmas A "
                  "and B), 4.2 (pairwise independent sample space, Lemmas 1 and 2), 4.4 (Algorithms C and D, "
                  "Theorem 3, the phase bound of Algorithm D)",
        notes="Phases are executed one after another; the P-RAM cost model is not simulated. Some "
              "constants of Theorem 1 and Lemmas B and C are illegible in the read copy, so the tests "
              "check the legible bounds (Lemma A, the 1/18 of Theorem 3 and Algorithm D's phase bound) "
              "and logarithmic growth.",
    ),
    verification=(
        _T + "test_output_is_a_maximal_independent_set",
        _T + "test_phases_grow_like_log_n",
        _T + "test_a_phase_removes_a_constant_fraction_of_edges",
        _T + "test_lemma_a_neighbourhood_probability",
        _T + "test_pairwise_independent_sample_space",
        _T + "test_algorithm_d_is_deterministic_and_bounded",
    ),
)

LUBY_SPECS = (LUBY,)
