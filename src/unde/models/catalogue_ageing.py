"""Specification of ageing by network interdependency of batch B02 (PM-485,
engine E1, no given network).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import DependencyAgeingRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b02_ageing.py::"

_ARGS = {"nodes_param": "N", "failure_param": "gamma0", "repair_param": "gamma1", "damage_param": "d",
         "death_param": "eta"}

AGEING = ModelSpec(
    id="PM-485", name="Interdependency model of ageing", engine="E1",
    summary="An organism is a network of parts that depend on each other. Parts fail and are repaired "
            "at random, and a part also fails when most of the parts it depends on have failed. "
            "Damage builds up slowly and then the whole network collapses suddenly, which gives "
            "mortality curves like those of real organisms.",
    rule=DependencyAgeingRule(**_ARGS),
    variants={"preferential": DependencyAgeingRule(**_ARGS, growth="preferential")},
    substrates=("none",),
    params=(
        ParamSpec(name="N", symbol="N", meaning="number of parts (nodes) of the organism", lower=2.0,
                  default=2500.0, default_origin="source", source_symbol="N",
                  default_reason="Vural et al., Fig. 1: N = 2500"),
        ParamSpec(name="gamma0", symbol="γ0", meaning="probability that a working part fails at a step",
                  lower=0.0, upper=1.0, default=0.0025, default_origin="source", source_symbol="γ0",
                  default_reason="Vural et al., Fig. 1: γ0 = 0.0025"),
        ParamSpec(name="gamma1", symbol="γ1", meaning="probability that a failed part is repaired at a "
                  "step", lower=0.0, upper=1.0, default=0.0, default_origin="source", source_symbol="γ1",
                  default_reason="Vural et al., Fig. 1: γ1 = 0"),
        ParamSpec(name="d", symbol="d", meaning="share of parts failed at the start", lower=0.0,
                  upper=1.0, default=0.0, default_origin="source", source_symbol="d",
                  default_reason="Vural et al., Fig. 1: d = 0"),
        ParamSpec(name="eta", symbol="η", meaning="vitality at or below which the organism is dead",
                  lower=0.0, upper=1.0, default=0.01, default_origin="source", source_symbol="η",
                  default_reason="Vural et al., Sec. II: η = φ(τ) = 1%"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.89.022811",
        implemented_from="D. C. Vural, G. Morrison, L. Mahadevan, Phys. Rev. E 89, 022811 (2014): the "
                         "authors' version arXiv:1301.6375v3, 'Increased network interdependency leads "
                         "to aging' (all pages read, with the supplement)",
        url="https://arxiv.org/pdf/1301.6375",
        read="full",
        locations="Sec. II (rules 1 to 3; algorithm steps 1a to 1d and 2a to 2e; η = 1%); Fig. 1 "
                  "(N = 2500, γ0 = 0.0025, γ1 = d = 0); Sec. IV, Eqs. (4) to (7)",
        notes="Each run grows a new dependency network with the source's step 1 ('neutral': uniform "
              "choice; variant 'preferential': choice in proportion to the total degree, in and out). "
              "A part breaks when strictly more than half of its providers are broken; with exactly "
              "half it keeps working. Step 2b is applied to every part independently. The run stops "
              "at death (vitality at most η) rather than when every part is broken.",
    ),
    analytic=("ageing_initial_slope_factor", "ageing_critical_vitality", "ageing_unlinked_vitality"),
    verification=(
        _T + "test_grown_networks_have_the_source_degree_statistics",
        _T + "test_vitality_first_falls_at_the_rate_of_eq_6",
        _T + "test_collapse_comes_near_the_critical_vitality_of_eq_7",
        _T + "test_lifetimes_sharpen_with_size_and_repair_prolongs_life",
    ),
)

AGEING_SPECS = (AGEING,)
