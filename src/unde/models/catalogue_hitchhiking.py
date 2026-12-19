"""Specification of the hitch-hiking model of batch B08 (PM-542, engine E4).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import HitchhikingRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b08_hitchhiking.py::"
_TAB = "a Table 1 row (N = 10^6, so p0 = 1/N)"
_R: dict[str, Any] = {f"{k}_param": k for k in ("s", "c", "h", "p0", "r0")}

HITCHHIKING = ModelSpec(
    id="PM-542", name="Selective sweep (genetic hitchhiking)", engine="E4",
    summary="A useful new mutation spreads through a population and carries its chromosome's neighbours "
            "with it. Neutral variants that happen to sit near the new mutation are dragged along or "
            "pushed out, and the closer they sit, the stronger the pull, so variation near the sweep is "
            "lost.",
    rule=HitchhikingRule(**_R),
    variants={"diploid": HitchhikingRule(**_R, diploid=True)},
    substrates=("none",),
    params=(
        ParamSpec(name="s", symbol="s", meaning="selective advantage of the favourable allele", lower=0.0,
                  upper=10.0, default=0.01, default_origin="source", default_reason=_TAB),
        ParamSpec(name="c", symbol="c", meaning="recombination fraction between the two loci", lower=0.0,
                  upper=0.5, default=1e-5, default_origin="source", default_reason=_TAB),
        ParamSpec(name="h", symbol="h", meaning="dominance of the favourable allele (diploid variant)",
                  lower=0.0, upper=1.0, default=0.5, default_origin="source",
                  default_reason="the additive case of Eq. 23, where diploid and haploid agree"),
        ParamSpec(name="p0", symbol="p0", meaning="starting frequency of the favourable allele", lower=0.0,
                  upper=1.0, default=1e-6, default_origin="source", default_reason=_TAB),
        ParamSpec(name="r0", symbol="R0", meaning="frequency of the neutral allele A on the b chromosomes",
                  lower=0.0, upper=1.0, default=0.5, default_origin="chosen",
                  default_reason="Fig. 2 takes equal frequencies of A and a; the new B chromosome carries "
                                 "a, so Q0 = 0 as the source assumes"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1017/s0016672300014634",
        implemented_from="J. Maynard Smith and J. Haigh, 'The hitch-hiking effect of a favourable gene', "
                         "Genetics Research 23 (1974), the publisher's open copy",
        url="https://doi.org/10.1017/s0016672300014634",
        read="full",
        locations="Sections 2-3: Eqs. 1-8 (haploid), 14, 15-21 (diploid), 26-29 (heterozygosity); Table 1; "
                  "Figs. 1-2",
        notes="Deterministic, as the source's Sections 2-3 are: the sweep always finishes, and the "
              "stochastic treatments of Section 4 (branching process) and Section 5 (a selectively "
              "maintained polymorphism at the linked locus, fixation probability) are not built. The run "
              "ends when the favourable allele reaches 1 - p0, the point the source uses in Eq. 24. "
              "R0 = 1/2 is chosen; the source leaves it free and uses 1/2 in Fig. 2.",
    ),
    analytic=("hitchhiking_p", "hitchhiking_q_minus_r", "hitchhiking_q_infinity", "hitchhiking_q_approx",
              "hitchhiking_equivalent_length"),
    verification=(
        _T + "test_haploid_map_matches_eqs_5_and_6",
        _T + "test_table_1",
        _T + "test_approximation_eq_14",
        _T + "test_closer_linkage_loses_more_variation",
        _T + "test_dominance_changes_the_effect",
        _T + "test_equivalent_length_of_chromosome",
    ),
)

HITCHHIKING_SPECS = (HITCHHIKING,)
