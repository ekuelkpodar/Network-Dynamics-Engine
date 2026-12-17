"""Specification of the arid vegetation automaton of batch B02 (PM-377,
engine E1).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, ParamSpec, SourceRef, VegetationFacilitationRule

_T = "tests/verification/test_b02_vegetation.py::"

_SRC = "Kéfi et al. 2007, Methods"

VEGETATION = ModelSpec(
    id="PM-377", name="Arid vegetation with local facilitation", engine="E1",
    summary="Cells of a landscape are vegetated, empty or degraded. Plants seed nearby and far away, "
            "die, and leave empty soil that can degrade; degraded soil recovers faster next to "
            "plants. Strong local facilitation gives power-law patch sizes; as grazing rises the "
            "large patches disappear before the landscape turns to desert.",
    rule=VegetationFacilitationRule(mortality_param="m", establishment_param="b", global_param="delta",
                                    competition_param="c", degradation_param="d",
                                    regeneration_param="r", facilitation_param="f",
                                    initial_param="cover0", degraded_param="degraded0"),
    params=(
        ParamSpec(name="m", symbol="m", meaning="death rate of a vegetated cell (grazing)", lower=0.0,
                  default=0.15, default_origin="source", source_symbol="m",
                  default_reason=f"{_SRC}, Fig. 2a: m = 0.15"),
        ParamSpec(name="b", symbol="b", meaning="establishment of seeds without competition, beta "
                  "epsilon (lower b is more arid)", lower=0.0, default=0.8, default_origin="source",
                  source_symbol="b", default_reason=f"{_SRC}, Fig. 2a: b = 0.8"),
        ParamSpec(name="delta", symbol="δ", meaning="share of seeds dispersed over the whole landscape "
                  "(the rest go to neighbours)", lower=0.0, upper=1.0, default=0.58,
                  default_origin="source", source_symbol="δ",
                  default_reason=f"{_SRC}, Fig. 2a: δ = 0.58"),
        ParamSpec(name="c", symbol="c", meaning="competition: how much vegetation cover lowers "
                  "establishment, beta g", lower=0.0, default=0.3, default_origin="source",
                  source_symbol="c", default_reason=f"{_SRC}, Fig. 2a: c = 0.3"),
        ParamSpec(name="d", symbol="d", meaning="degradation rate of an empty cell", lower=0.0,
                  default=0.2, default_origin="source", source_symbol="d",
                  default_reason=f"{_SRC}, Fig. 2a: d = 0.2"),
        ParamSpec(name="r", symbol="r", meaning="regeneration rate of a degraded cell with no vegetated "
                  "neighbours", lower=0.0, default=0.0001, default_origin="source", source_symbol="r",
                  default_reason=f"{_SRC}, Fig. 2a: r = 0.0001"),
        ParamSpec(name="f", symbol="f", meaning="local facilitation: extra regeneration per share of "
                  "vegetated neighbours", lower=0.0, default=0.52, default_origin="source",
                  source_symbol="f", default_reason=f"{_SRC}, Fig. 2a: f = 0.52"),
        ParamSpec(name="cover0", symbol="ρ+(0)", meaning="share of cells vegetated at the start (the "
                  "rest start empty)", lower=0.0, upper=1.0, default=0.5, default_origin="chosen",
                  default_reason="the source does not give the starting state; half the cells "
                                 "vegetated at random"),
        ParamSpec(name="degraded0", symbol="ρ-(0)/(1-ρ+(0))", meaning="share of the cells without "
                  "vegetation that start degraded (see degraded0 for the rest)", lower=0.0, upper=1.0,
                  default=0.0, default_origin="chosen",
                  default_reason="the source does not give the starting state; set it near 1 with a "
                                 "low cover0 to start near the desert"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/nature06111",
        implemented_from="S. Kéfi, M. Rietkerk, C. L. Alados, Y. Pueyo, V. P. Papanastasis, A. ElAich, "
                         "P. C. de Ruiter, 'Spatial vegetation patterns and imminent desertification "
                         "in Mediterranean arid ecosystems', Nature 449, 213 (2007) (the authors' "
                         "copy, all pages read with the Methods; the online supplement was not read)",
        url="https://dspace.library.uu.nl/bitstream/handle/1874/25838/kefi_07_spatialvegetationpatterns.pdf",
        read="full",
        locations="Methods, 'Model definition' (rates w) and 'Parameter values used for the "
                  "simulations'; text beside Fig. 3 (100 x 100 grid, asynchronous updates, patches "
                  "by shared edges); Figs. 2 and 3",
        notes="Any network without link weights can be given; the source uses a 100 x 100 grid "
              "with four neighbours (its boundary is not stated). The source writes c without "
              "defining it; from G(rho+) = epsilon - g rho+ and b = beta epsilon it is beta g. The "
              "colonisation rate is set to 0 when b - c rho+ is negative. The starting state is not "
              "stated: here a share cover0 of cells is vegetated, a share degraded0 of the rest degraded and the others empty. One time unit "
              "is k rounds of N random picks with each change made with probability rate / k (k the "
              "largest total rate, rounded up). The Fig. 3 parameter list reads 'r = 0.9' and "
              "'r = 0.0001'; the first is taken to be f = 0.9. Patch sizes are summed over the "
              "second half of the run (the source counts them over 2,000 time steps once the "
              "densities are stationary).",
    ),
    analytic=("vegetation_well_mixed_equilibrium",),
    verification=(
        _T + "test_well_mixed_limit_matches_the_rate_equations",
        _T + "test_strong_facilitation_gives_a_power_law",
        _T + "test_grazing_removes_the_large_patches",
        _T + "test_deviation_appears_just_before_the_desert",
    ),
)

VEGETATION_SPECS = (VEGETATION,)
