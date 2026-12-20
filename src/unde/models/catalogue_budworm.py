"""Specification of the spruce budworm model of batch B10 (PM-343,
engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import BudwormRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b10_budworm.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in (
    "budworm_growth", "capacity", "predation", "half_density", "surface_growth",
    "surface_capacity", "energy_capacity", "energy_growth", "consumption", "energy_threshold",
    "start_surface", "start_energy", "start_budworm", "outbreak", "step", "block")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


BUDWORM = ModelSpec(
    id="PM-343", name="Spruce budworm outbreak", engine="E4",
    summary="Birds hold the budworm to a few larvae a branch while the forest is young, because a "
            "small forest saturates them quickly. The forest grows for decades, the birds lose "
            "their grip, and the budworm jumps by two orders of magnitude in a couple of years. "
            "The outbreak eats the trees' energy reserve, the forest collapses, and the cycle "
            "starts again.",
    rule=BudwormRule(**_R),
    variants={"regenerating": BudwormRule(**_R, regenerating=True),
              "fixed-forest": BudwormRule(**_R, fixed_forest=True)},
    substrates=("none",),
    params=(
        _p("budworm_growth", "r_B", "intrinsic growth rate of the budworm", 1.52,
           "r_B = 1.52/year, the Level III value of Table 1, from a maximum growth of 4.56 "
           "between generations", origin="source", unit="1/year", upper=100.0),
        _p("capacity", "K'", "budworm the branches can carry, per branch", 335.0,
           "K' = 335 larvae/branch, the value the Level III text adopts; Table 1 prints 355, but "
           "335 is what its own Q = 302 and M = 0.71 are computed from", origin="source",
           unit="larvae/branch", upper=100000.0),
        _p("predation", "beta", "largest rate at which the birds take budworm", 43200.0,
           "beta = 43 200 larvae/acre/year, the Level III value for three classes of "
           "insectivorous birds", origin="source", unit="larvae/acre/year", upper=1e9),
        _p("half_density", "alpha'", "budworm per branch at which predation half-saturates", 1.11,
           "alpha' = 1.11 larvae/branch, the average over the three bird classes weighted by "
           "their share of the predation", origin="source", unit="larvae/branch", upper=1000.0),
        _p("surface_growth", "r_S", "intrinsic growth rate of the branch surface", 0.095,
           "r_S = 0.095/year, fitted to a branch-surface history after an outbreak; the Level II "
           "estimate of 0.15 is what gives outbreaks about forty years apart", origin="source",
           unit="1/year", upper=100.0),
        _p("surface_capacity", "K_S", "branch surface of a fully grown forest", 25440.0,
           "K_S = 25.44 x 10^3 branches/acre, from the same fit", origin="source",
           unit="branches/acre", upper=1e9),
        _p("energy_capacity", "K_E", "largest energy reserve of the trees", 1.0,
           "K_E = 1: the reserve is an intensive quantity, so the source scales it to one",
           origin="source", upper=1000.0),
        _p("energy_growth", "r_E", "intrinsic growth rate of that reserve", 0.92,
           "r_E = 0.92/year: foliage grows at most 1.26-fold a year, so r_E = 4 ln(1.26)",
           origin="source", unit="1/year", upper=100.0),
        _p("consumption", "P", "reserve one larva eats in a year", 0.00195,
           "P = 1.95 x 10^-3 per larva, the Level III value", origin="source",
           unit="1/larva", upper=100.0),
        _p("energy_threshold", "T_E", "reserve below which the trees stop supporting budworm",
           0.04, "the source introduces T_E in Eqs. 20-22 but prints no value, asking only that "
                 "it be small against K_E; 0.04 is small, keeps the reserve positive, and gives "
                 "outbreaks 38 years apart at the r_S = 0.15 the source says gives a period of "
                 "about forty years", upper=1000.0),
        _p("start_surface", "S(0)", "branch surface at the start", 1272.0,
           "a twentieth of the carrying capacity, which is where the branch surface of Fig. 5 "
           "starts and puts the end of its outbreak cycle in year 43, as the source states",
           unit="branches/acre", upper=1e9),
        _p("start_energy", "E(0)", "energy reserve at the start", 1.0,
           "Fig. 5 starts the reserve at its capacity", origin="source", upper=1000.0),
        _p("start_budworm", "B(0)/S", "budworm per branch at the start", 0.1,
           "Fig. 5 starts the budworm too low to read off the figure; the outbreak year moves by "
           "less than a year over a hundredfold range of this value", unit="larvae/branch",
           upper=100000.0),
        _p("outbreak", "B_out", "budworm per branch that counts as an outbreak", 50.0,
           "fifty larvae a branch, a sixth of the carrying capacity and more than a hundred times "
           "the endemic level, so the count does not depend on where the line is drawn",
           unit="larvae/branch", upper=100000.0),
        _p("step", "dt", "longest integration step", 0.25,
           "a quarter of a year; halving it moves the year of the collapse by under a hundredth",
           unit="year", upper=100.0),
        _p("block", "block", "time between recorded rows", 0.25,
           "a quarter of a year a row, short against the decades the forest takes to grow",
           unit="year", upper=1000.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.2307/3939",
        implemented_from="D. Ludwig, D. D. Jones and C. S. Holling, 'Qualitative analysis of "
                         "insect outbreak systems: the spruce budworm and forest', Journal of "
                         "Animal Ecology 47 (1978) 315-332, the copy on the San Diego State "
                         "University course pages",
        url="https://jmahaffy.sdsu.edu/courses/f09/math636/beamer/budworm.pdf",
        read="full",
        locations="Section 'The budworm model' for Eqs. 1-9 and the scaling, 'The forest' for "
                  "Eqs. 10-17, 'Regeneration' for Eqs. 20-22, Table 1 and the Level III text "
                  "(pp. 326-328) for the parameter values, Fig. 5 for the integrated time course, "
                  "and the Appendix for Eqs. A3-A4 and the cusp",
        notes="The three-equation model, its regenerating form and the fast budworm subsystem are "
              "built, together with the fold curve, its cusp and the aggregate parameters R, Q "
              "and M. Table 1 prints K' = 355 in the Level III column, but the text adopts 335 "
              "and both Q = 302 and M = 0.71 follow from 335, so 335 is used. The text also "
              "prints R = 1.72 (S/K_S) where Table 1 and its own parameters give 0.994 (S/K_S); "
              "the table's value is used. The dimensionless phase portraits of Figs. 2-4 and the "
              "exploitation policies of the closing section are not built.",
    ),
    analytic=("budworm_scaled_growth", "budworm_scaled_capacity", "budworm_consumption_ratio",
              "budworm_forest_can_balance", "budworm_balance", "budworm_equilibria",
              "budworm_is_bistable", "budworm_critical_growth", "budworm_critical_capacity",
              "budworm_cusp", "budworm_folds", "budworm_fold_slope"),
    verification=(
        _T + "test_cusp_of_the_fold_curve",
        _T + "test_outbreaks_need_scaled_growth_above_a_half",
        _T + "test_level_three_aggregate_parameters",
        _T + "test_a_growing_forest_brings_one_outbreak",
        _T + "test_a_young_forest_holds_the_budworm_at_its_endemic_level",
        _T + "test_a_mature_forest_settles_on_the_outbreak_branch",
        _T + "test_the_regenerating_model_repeats_outbreaks",
        _T + "test_a_light_eater_lets_the_forest_balance",
    ),
)

BUDWORM_SPECS = (BUDWORM,)
