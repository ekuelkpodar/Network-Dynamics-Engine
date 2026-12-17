"""Specification of Schumpeterian creative destruction of batch B02 (PM-571,
engine E1, no given network).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, ParamSpec, SchumpeterRule, SourceRef

_T = "tests/verification/test_b02_schumpeter.py::"

SCHUMPETER = ModelSpec(
    id="PM-571", name="Schumpeterian creative-destruction model", engine="E1",
    summary="Goods exist or not. Pairs of existing goods can produce a new good, and other pairs can "
            "drive a good out of the market. Each good follows the balance of the productions and "
            "destructions acting on it, and rare spontaneous inventions and losses keep the economy "
            "moving: long calm plateaus of diversity alternate with bursts of restructuring.",
    rule=SchumpeterRule(goods_param="N", production_param="r_pos", destruction_param="r_neg",
                        innovation_param="p", initial_param="D0"),
    substrates=("none",),
    params=(
        ParamSpec(name="N", symbol="N", meaning="number of possible goods", lower=3.0, default=100.0,
                  default_origin="source", source_symbol="N",
                  default_reason="Thurner et al., Fig. 4: N = 10^2"),
        ParamSpec(name="r_pos", symbol="r+", meaning="mean number of productive pairs per good",
                  lower=0.0, default=10.0, default_origin="source", source_symbol="r+",
                  default_reason="Thurner et al., Fig. 4: r+ = 10"),
        ParamSpec(name="r_neg", symbol="r-", meaning="mean number of destructive pairs per good",
                  lower=0.0, default=15.0, default_origin="source", source_symbol="r-",
                  default_reason="Thurner et al., Fig. 4: r- = 15"),
        ParamSpec(name="p", symbol="p", meaning="probability that a good's state flips spontaneously "
                  "at its update (innovation or disaster)", lower=0.0, upper=1.0, default=0.0002,
                  default_origin="source", source_symbol="p",
                  default_reason="Thurner et al., Fig. 4: p = 2 x 10^-4"),
        ParamSpec(name="D0", symbol="D(0)", meaning="share of goods present at the start", lower=0.0,
                  upper=1.0, default=0.2, default_origin="source", source_symbol="D(0)",
                  default_reason="Thurner et al., Fig. 4: 20 randomly chosen goods of 100"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1088/1367-2630/12/7/075029",
        implemented_from="S. Thurner, P. Klimek, R. Hanel, New J. Phys. 12, 075029 (2010): the authors' "
                         "version arXiv:0909.3482v1, 'Schumpeterian economic dynamics as a quantifiable "
                         "minimum model of evolution' (all pages read)",
        url="https://arxiv.org/pdf/0909.3482v1",
        read="full",
        locations="Sec. 2.1 to 2.6 (goods, production and destruction tables, Eq. 3, the algorithm); "
                  "random tables with P(alpha = 1) = r / C(N, 2); Figs. 4 to 6; Table 1",
        notes="The read version is the arXiv preprint, whose title differs slightly from the "
              "published one. A productive or destructive pair is two distinct goods; it may include "
              "the good it acts on (the source does not exclude it). 'Each good updated once per time "
              "step in random order' is read as a random permutation. The spontaneous flip comes "
              "after the rule update of the same good. Not built: the variants of Sec. 4 "
              "(hierarchical competition, scale-free tables, lifetimes, bounded rationality).",
    ),
    analytic=("schumpeter_closure",),
    verification=(
        _T + "test_constructive_rules_alone_reach_the_closure",
        _T + "test_balance_of_rules_sets_the_diversity",
        _T + "test_innovation_rate_sets_the_three_regimes_of_figure_6",
        _T + "test_diversity_changes_are_fat_tailed",
    ),
)

SCHUMPETER_SPECS = (SCHUMPETER,)
