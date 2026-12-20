"""Specification of the rate-and-state seismicity model of batch B10
(PM-378, engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, SeismicityRule, SourceRef

_T = "tests/verification/test_b10_seismicity.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in (
    "friction", "normal_stress", "shear_stress", "stressing_rate", "reference_rate",
    "background", "shear_step", "normal_step", "alpha", "step_time", "mainshock_drop",
    "crack_radius", "outer_distance", "samples", "region_inner", "region_outer",
    "log_amplitude", "log_scale", "step", "first_block", "growth")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


SEISMICITY = ModelSpec(
    id="PM-378", name="Rate-and-state seismicity", engine="E4",
    summary="Aftershocks read as the response of a population of earthquake nucleation sources "
            "to a jump in stress. One state variable carries the whole population, a stress "
            "step divides it by the exponential of the step, and the rate of earthquakes is "
            "its reciprocal. Out of that comes Omori's law, a prediction that aftershocks last "
            "as long as the mainshock's recurrence time divided by its stress drop, and an "
            "aftershock zone that appears to spread with time.",
    rule=SeismicityRule(**_R),
    variants={"held_fixed": SeismicityRule(**_R, held_fixed=True),
              "logarithmic": SeismicityRule(**_R, logarithmic=True)},
    substrates=("none",),
    params=(
        _p("friction", "A", "rate-dependence of fault friction", 0.01,
           "A = 0.01, the value the source's numerical examples use; laboratory measurements "
           "run from 0.005 to 0.012", origin="source", lower=1e-4, upper=0.1),
        _p("normal_stress", "sigma", "effective normal stress on the faults", 100.0,
           "100 MPa, a seismogenic depth of some ten kilometres with hydrostatic pore pressure; "
           "the source leaves this open and works throughout in the product A sigma",
           unit="MPa", lower=1e-3, upper=1e4),
        _p("shear_stress", "tau_0", "shear stress standing before the step", 50.0,
           "half the normal stress, a fault near the usual coefficient of friction; only a step "
           "in normal stress makes the model depend on it", unit="MPa", upper=1e4),
        _p("stressing_rate", "tau dot", "rate at which the volume is stressed after the step",
           0.1, "0.1 MPa a year, which with A sigma = 1 MPa makes the aftershock duration ten "
                "years", unit="MPa a year", lower=1e-9, upper=1e4),
        _p("reference_rate", "tau dot_r", "stressing rate the background rate refers to", 0.1,
           "the same rate: the volume was at steady state before the mainshock",
           unit="MPa a year", lower=1e-9, upper=1e4),
        _p("background", "r", "earthquakes a year at that reference rate", 100.0,
           "a hundred a year, so the rates read as multiples of a round number",
           unit="earthquakes a year", lower=1e-9, upper=1e9),
        _p("shear_step", "delta tau", "step in shear stress the mainshock applies", 3.0,
           "3 MPa, which is three times A sigma and one of the curves of Fig. 2",
           origin="source", unit="MPa", lower=-1e4, upper=1e4),
        _p("normal_step", "delta sigma", "step in effective normal stress", 0.0,
           "none: the source's applications hold the normal stress constant", origin="source",
           unit="MPa", lower=-1e4, upper=1e4),
        _p("alpha", "alpha", "how far a change of normal stress acts on the state", 0.23,
           "alpha = 0.23, the only experimental determination the source cites (Linker and "
           "Dieterich, 1992)", origin="source", upper=1.0),
        _p("step_time", "t_s", "time at which the mainshock strikes", 0.0,
           "the source sets t to zero at the stress step", origin="source", unit="year",
           upper=1e6),
        _p("mainshock_drop", "delta tau_e", "stress drop on the mainshock rupture", -10.0,
           "-10 MPa, which is the -delta tau_e / A sigma = 10 of Figs. 4 and 5; by Eq. 19 it "
           "makes the recurrence time a hundred years", origin="source", unit="MPa",
           lower=-1e4, upper=-1e-6),
        _p("crack_radius", "c", "radius of the mainshock rupture", 5.0,
           "5 km, a magnitude six or so; only the ratio of distance to radius matters",
           unit="km", lower=1e-6, upper=1e4),
        _p("outer_distance", "x_max", "end of the distance profile, in crack radii", 2.0,
           "two crack radii, the range of Fig. 4", origin="source", lower=1.001, upper=1e3),
        _p("samples", "n_x", "distances the profile is reported at", 60.0,
           "sixty, fine enough to draw Fig. 4", lower=2.0, upper=1e4),
        _p("region_inner", "x_1", "inner edge of the ring counted, in crack radii", 1.001,
           "1.001 crack radii, the inner edge the source counts from in Fig. 5",
           origin="source", lower=1.0, upper=1e3),
        _p("region_outer", "x_2", "outer edge of that ring, in crack radii", 1.3,
           "1.3 crack radii, the narrowest ring of Fig. 5a, which is the one whose decay the "
           "source reads the exponent 0.8 off", origin="source", lower=1.0, upper=1e3),
        _p("log_amplitude", "u", "size of the logarithmic stressing of Eq. B18", 1.0,
           "1 MPa a logarithm, which is A sigma", unit="MPa", upper=1e4),
        _p("log_scale", "w", "time scale inside that logarithm", 1.0,
           "one a year", unit="per year", lower=1e-9, upper=1e9),
        _p("step", "dt", "longest integration step", 0.01,
           "a hundredth of a year, a thousandth of the relaxation time", unit="year",
           lower=1e-12, upper=1e3),
        _p("first_block", "block_0", "time the first recorded row covers", 1e-4,
           "a ten-thousandth of a year, which puts the first row at 10^-5 of the aftershock "
           "duration, the left edge of Fig. 2", unit="year", lower=1e-12, upper=1e3),
        _p("growth", "g", "factor the recorded interval grows by each row", 1.04,
           "four percent a row, which covers six decades of time in three hundred rows",
           lower=1.0, upper=2.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1029/93jb02581",
        implemented_from="J. H. Dieterich, 'A constitutive law for rate of earthquake production "
                         "and its application to earthquake clustering', Journal of Geophysical "
                         "Research 99 (1994) 2601-2618, the copy deposited on Zenodo",
        url="https://doi.org/10.1029/93jb02581",
        read="full",
        locations="The Model section for the state variable and Eqs. 9-11, the Application to "
                  "Earthquake Clustering section for Eqs. 12-22 with Figs. 2-5, and Appendix B "
                  "for the general evolution equation B14 and the solutions B7, B11, B17, B21 "
                  "and B25",
        notes="The state variable, the rate law, the stress step, the aftershock decay of Eqs. "
              "12 and 13, Omori's law with the coefficients of Eqs. 15-17, the merge time of "
              "Eq. 18, the duration of Eq. 19 and the spatial pattern of Eqs. 20-22 are all "
              "built, and the run reproduces the source's own numbers: the rate just after the "
              "step is the exponential of the step over A sigma, the decay follows the 1/t line "
              "between the merge time and the duration, and the rate counted over a wide ring "
              "around the rupture falls off as t^-0.8 rather than t^-1, as the source reports "
              "for Fig. 5. The effective normal stress is not given anywhere in the source, "
              "which works throughout in the product A sigma, so it is chosen here; every "
              "result depends on the product alone. Appendix A, the nucleation calculation that "
              "the state variable is derived from, is not built, nor are the earthquake-pair "
              "statistics of the paper's later sections, which are an application of Eq. 12 to "
              "catalogue data rather than a mechanism of their own.",
    ),
    analytic=("seismicity_steady_state", "seismicity_relaxation_time", "seismicity_rate",
              "seismicity_state_after_step", "seismicity_state_constant_stress",
              "seismicity_state_linear_stress", "seismicity_state_log_stress",
              "seismicity_after_step", "seismicity_after_step_fixed",
              "seismicity_omori_coefficients", "seismicity_omori", "seismicity_merge_time",
              "seismicity_duration_from_recurrence", "seismicity_crack_stress",
              "seismicity_rate_at_distance", "seismicity_zone_edge"),
    verification=(
        _T + "test_the_state_variable_settles_and_the_rate_follows_it",
        _T + "test_a_stress_step_multiplies_the_rate_by_the_exponential_of_the_step",
        _T + "test_the_run_follows_the_closed_form_of_the_decay",
        _T + "test_the_decay_is_omori_law_when_the_stressing_stops",
        _T + "test_the_duration_is_the_recurrence_time_over_the_stress_drop",
        _T + "test_the_aftershock_zone_appears_to_spread",
        _T + "test_a_wide_ring_decays_more_slowly_than_a_point",
    ),
)

SEISMICITY_SPECS = (SEISMICITY,)
