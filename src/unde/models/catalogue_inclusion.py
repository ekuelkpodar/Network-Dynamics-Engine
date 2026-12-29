"""Specification of the inclusion process of batch B15 (PM-566, engine E9).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import InclusionRule, ModelSpec, SourceRef
from ._b15 import p, wiring

_T = "tests/verification/test_b15_inclusion.py::"
_R = wiring("sites", "density", "m", "p", "q", "horizon", "warmup", "report")

INCLUSION = ModelSpec(
    id="PM-566", name="Inclusion process", engine="E9",
    summary="Particles hop between sites, each at a rate that grows with the number of "
            "particles already at the target: m/2 for plain diffusion plus one for every "
            "particle there. When the diffusion strength m is small, attraction wins and the "
            "particles gather on one or a few sites; with a drift on a closed chain almost "
            "all of them pile up at the end.",
    rule=InclusionRule(**_R),
    variants={
        "asymmetric_chain": InclusionRule(**_R, walk="chain"),
        "complete_graph": InclusionRule(**_R, walk="complete"),
    },
    substrates=("none",),
    analytic=("canonical_marginal",),
    params=(
        p("sites", "N", "number of sites", 2.0, "two sites, Section 4.2", origin="source",
          lower=2.0, upper=500.0),
        p("density", "rho", "particles per site (K = rho N)", 10.0, "density rho, Section 4",
          origin="source", lower=1e-3, upper=1e5),
        p("m", "m", "diffusion strength: rate m/2 per particle besides the attraction", 1.0,
          "generator (1)", origin="source", lower=1e-6, upper=1e3),
        p("p", "p", "rate to the right on the chain", 1.0, "generator (15)", origin="source",
          lower=1e-6, upper=1e3),
        p("q", "q", "rate to the left on the chain", 0.5, "generator (15), p > q",
          origin="source", lower=1e-6, upper=1e3),
        p("horizon", "T", "length of the run", 2000.0, "long enough for stationary averages",
          lower=1e-3, upper=1e7),
        p("warmup", "T_0", "time left out of the averages", 100.0, "a short warm-up",
          lower=0.0, upper=1e7),
        p("report", "dt", "time between recorded points", 10.0, "ten time units",
          lower=1e-3, upper=1e7),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1007/s10955-011-0151-9",
        implemented_from="S. Grosskinsky, F. Redig and K. Vafayi, 'Condensation in the "
                         "inclusion process and related models', arXiv 1009.2799v2 (2011), the "
                         "preprint of J. Stat. Phys. 142 (2011) 952-974",
        url="https://arxiv.org/abs/1009.2799",
        read="sections",
        locations="Section 2 (generator (1), stationary product measures (3)-(5), Theorem "
                  "2.1, canonical measures), Section 3.1 (ASIP (15), Theorem 3.1), Section 4 "
                  "(Theorem 4.1, Propositions 4.1-4.2, Remark 4.1)",
        substitute=False,
        notes="Built from the arXiv preprint, which Ekue approved on 2026-12-29 because "
              "Springer, which hosts the open-access article, answered 503 all day. The "
              "Brownian energy process (Section 5) and the infinite-volume limits of Section "
              "4.3 are not built (REGISTRY_ISSUES 42).",
    ),
    verification=(
        _T + "test_two_sites_match_the_canonical_measure",
        _T + "test_ring_matches_the_canonical_measure",
        _T + "test_two_sites_beta_limit_proposition_4_2",
        _T + "test_small_m_condenses_on_one_site",
        _T + "test_asymmetric_chain_condenses_on_the_right_theorem_3_1",
        _T + "test_independent_walkers_do_not_condense",
    ),
)

INCLUSION_SPECS = (INCLUSION,)
