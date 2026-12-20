"""Specification of Daisyworld, batch B10 (PM-525, engine E4).  Listed
in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import DaisyworldRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b10_daisyworld.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in (
    "death", "fertile", "solar", "stefan", "insulation", "albedo_ground", "albedo_black",
    "albedo_white", "optimum", "curvature", "start_area", "luminosity_start", "luminosity_step",
    "step", "settle", "tolerance")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


DAISY = ModelSpec(
    id="PM-525", name="Daisyworld", engine="E4",
    summary="A planet with two kinds of daisy, one dark and one pale. Dark daisies warm their "
            "own patch and the planet; pale ones cool it. Each grows fastest at the same "
            "temperature, so as the sun brightens the pale ones take over from the dark ones and "
            "the planet holds its temperature almost steady over a wide range of sunlight, "
            "without anything in the model aiming at that.",
    rule=DaisyworldRule(**_R),
    variants={"black-only": DaisyworldRule(**_R, black_only=True),
              "white-only": DaisyworldRule(**_R, white_only=True),
              "cooling": DaisyworldRule(**_R, cooling=True),
              "white-only-cooling": DaisyworldRule(**_R, white_only=True, cooling=True),
              "quartic": DaisyworldRule(**_R, quartic=True)},
    substrates=("none",),
    params=(
        _p("death", "gamma", "share of the daisies that die each unit of time", 0.3,
           "gamma = 0.3 in the legend of Fig. 1", origin="source", upper=0.999),
        _p("fertile", "p", "fertile share of the planet's surface", 1.0,
           "P = 1.0 in the legend of Fig. 1", origin="source", lower=0.001, upper=1.0),
        _p("solar", "S", "solar flux at luminosity one", 917.0,
           "S = 9.17 x 10^5 erg/cm^2/s in the legend of Fig. 1, which is 917 W/m^2",
           origin="source", unit="W/m^2", lower=1.0, upper=1e6),
        _p("stefan", "sigma", "Stefan-Boltzmann constant", 5.67e-8,
           "the physical constant", unit="W/m^2/K^4", lower=1e-12, upper=1.0),
        _p("insulation", "q'", "temperature a patch gains per unit of albedo below the planet's",
           20.0, "q' = 20 in the legend of Fig. 1, which is how far a patch is allowed to differ "
                 "from the planetary temperature", origin="source", unit="K", upper=1000.0),
        _p("albedo_ground", "A_g", "albedo of bare ground", 0.5,
           "A_g = 0.5 in the legend of Fig. 1", origin="source", upper=1.0),
        _p("albedo_black", "A_b", "albedo of the dark daisies", 0.25,
           "A_b = 0.25 in Fig. 1(b) and 1(d)", origin="source", upper=1.0),
        _p("albedo_white", "A_w", "albedo of the pale daisies", 0.75,
           "A_w = 0.75 in Fig. 1(c) and 1(d)", origin="source", upper=1.0),
        _p("optimum", "T_opt", "temperature at which a daisy grows fastest", 22.5,
           "Eq. 3 peaks at 22.5 C", origin="source", unit="C", lower=-200.0, upper=1000.0),
        _p("curvature", "c", "how sharply growth falls away from that temperature", 0.003265,
           "the constant of Eq. 3, which puts the two zeros of the growth rate at 5 C and 40 C",
           origin="source", unit="1/K^2", lower=1e-9, upper=1.0),
        _p("start_area", "a_0", "area a kind is seeded with where it has died out", 0.01,
           "the source sets an absent kind to 0.01 before each new luminosity", origin="source",
           lower=1e-9, upper=0.5),
        _p("luminosity_start", "L_0", "luminosity the sweep starts from", 0.6,
           "Fig. 1 runs the luminosity from 0.6", origin="source", lower=0.001, upper=100.0),
        _p("luminosity_step", "dL", "step in luminosity between rows", 0.01,
           "a hundred and twenty steps across the range of Fig. 1; halving the step moves the "
           "luminosity at which life appears by 0.005 and the regulated span by 0.03 K",
           lower=1e-6, upper=10.0),
        _p("step", "dt", "integration step within one luminosity", 0.1,
           "a tenth of a unit of time, short against the tens of units a daisy population takes "
           "to settle", upper=100.0),
        _p("settle", "n_settle", "most steps spent settling one luminosity", 5000.0,
           "five hundred units of time, several times what the areas need to stop moving",
           lower=10.0, upper=1e7),
        _p("tolerance", "eps", "movement in an area that counts as settled", 1e-8,
           "a hundred-millionth of the planet's area in one step; a tighter tolerance moves the "
           "regulated span by under 0.03 K", lower=1e-15, upper=1.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.3402/tellusb.v35i4.14616",
        implemented_from="A. J. Watson and J. E. Lovelock, 'Biological homeostasis of the global "
                         "environment: the parable of Daisyworld', Tellus 35B (1983) 284-289, "
                         "the scan on the University of Tokyo's atmospheric science pages",
        url="http://www.iai.ga.a.u-tokyo.ac.jp/earth/member/sato/daisy/WatsonLovelock1983.pdf",
        read="full",
        locations="Section 2 for Eqs. 1-8, Section 3 with Fig. 1 for the steady state, Eqs. 10-14 "
                  "and the slope dT_e/dL, and the figure legend for the parameter values",
        notes="The two-species model, the one-species cases of Figs. 1(b) and 1(c), the downward "
              "sweep that shows the hysteresis, and the exact local temperature of Eq. 6 "
              "alongside its linear form are built, together with the closed forms of Eqs. 10-14 "
              "and the slope of the planetary temperature. Section 4, which removes the negative "
              "feedback, and Section 5, on the response to a catastrophe, are not built.",
    ),
    analytic=("daisy_growth", "daisy_growth_limits", "daisy_planet_temperature",
              "daisy_local_temperature", "daisy_local_temperature_quartic",
              "daisy_insulation_constant", "daisy_steady_temperatures",
              "daisy_steady_bare_ground", "daisy_temperature_slope"),
    verification=(
        _T + "test_the_growth_curve_of_equation_three",
        _T + "test_the_steady_state_temperatures_do_not_depend_on_the_sun",
        _T + "test_the_two_species_planet_holds_its_temperature",
        _T + "test_the_planet_cools_as_the_sun_brightens",
        _T + "test_one_species_still_regulates",
        _T + "test_neutral_daisies_change_nothing",
        _T + "test_the_white_only_planet_shows_hysteresis",
        _T + "test_the_quartic_and_linear_local_temperatures_agree",
    ),
)

DAISY_SPECS = (DAISY,)
