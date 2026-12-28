"""Specification of the progressive-collapse model of batch B10
(PM-364, engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, ProgressiveCollapseRule, SourceRef

_T = "tests/verification/test_b10_collapse.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in (
    "height", "gravity", "compaction", "density", "density_slope", "start_depth", "story",
    "crush_energy", "energy_slope", "heated_strength", "ejected", "step", "block")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


COLLAPSE = ModelSpec(
    id="PM-364", name="Progressive structural collapse", engine="E4",
    summary="A block of floors drops one storey onto the floors below. If its kinetic energy is "
            "larger than the energy that storey can absorb as it is crushed, the block carries "
            "on, heavier than before, and the next storey faces a harder impact. Nothing about "
            "the strength of the columns can stop it once that first comparison goes the wrong "
            "way.",
    rule=ProgressiveCollapseRule(**_R),
    variants={"demolition": ProgressiveCollapseRule(**_R, demolition=True),
              "crush-down-only": ProgressiveCollapseRule(**_R, crush_down_only=True)},
    substrates=("none",),
    params=(
        _p("height", "H", "height of the tower", 416.0,
           "the source gives the free fall from the tower top as 9.21 s, which is 416 m under "
           "gravity", origin="source", unit="m", lower=1.0, upper=10000.0),
        _p("gravity", "g", "gravitational acceleration", 9.81,
           "standard gravity", unit="m/s^2", lower=0.01, upper=1000.0),
        _p("compaction", "lambda", "fraction of its height a crushed storey keeps", 0.18,
           "lambda = 0.18, the value used for the World Trade Center in Figs. 6 and 7",
           origin="source", upper=0.999),
        _p("density", "mu", "mass of the tower per unit height", 770000.0,
           "mu = 7.7 x 10^5 kg/m, the uniform value of Fig. 6", origin="source", unit="kg/m",
           lower=1.0, upper=1e9),
        _p("density_slope", "mu_1", "extra mass per unit height at the base", 0.0,
           "uniform by default; the graded panels of Fig. 6 use mu = (6.66 + 2.08 Z) x 10^5 kg/m, "
           "which is a base of 6.66e5 and a slope of 2.08e5", unit="kg/m", lower=-1e9, upper=1e9),
        _p("start_depth", "z_0", "depth below the top at which the collapse starts", 80.0,
           "z_0 = 80 m in Figs. 6 and 7", origin="source", unit="m", lower=0.1, upper=10000.0),
        _p("story", "h", "height of one storey", 3.7,
           "h = 3.7 m in Figs. 6 and 7", origin="source", unit="m", lower=0.01, upper=1000.0),
        _p("crush_energy", "W_f", "energy one storey absorbs as it is crushed", 5e8,
           "W_f = 0.5 GN m, the reference value of Fig. 6; the figure runs it from 0 to 2.4 GN m, "
           "and at 2.4 GN m the collapse is arrested", origin="source", unit="J", upper=1e12),
        _p("energy_slope", "W_1", "extra crushing energy at the base", 0.0,
           "uniform by default; the graded panels of Fig. 6 use W_f(0.86 + 0.27 Z)", unit="J",
           lower=-1e12, upper=1e12),
        _p("heated_strength", "f_heat", "share of its strength the storey that failed keeps", 0.5,
           "the source halves F_c over the storey that was heated and failed first",
           origin="source", upper=1.0),
        _p("ejected", "kappa_out", "share of the mass thrown clear of the tower", 0.0,
           "Fig. 6 lists no ejected fraction, so none is taken out", upper=0.999),
        _p("step", "dt", "integration step", 1e-4,
           "a tenth of a millisecond; halving it moves the duration by under a millisecond",
           unit="s", upper=1.0),
        _p("block", "block", "time between recorded rows", 0.05,
           "a twentieth of a second a row, which resolves a collapse of about ten seconds",
           unit="s", upper=100.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1061/(asce)0733-9399(2007)133:3(308)",
        implemented_from="Z. P. Bazant and M. Verdure, 'Mechanics of progressive collapse: "
                         "learning from World Trade Center and building demolitions', Journal of "
                         "Engineering Mechanics 133 (2007) 308-319, the copy indexed by typeset.io",
        url="https://typeset.io/papers/mechanics-of-progressive-collapse-learning-from-world-trade-1a7v7qb6qy",
        read="full",
        locations="'Energy Criterion of Progressive Collapse Trigger' for Eqs. 3-6, "
                  "'Differential Equations of Progressive Collapse or Demolition' for Eqs. 11-18, "
                  "'Dimensionless Formulation' for Eqs. 19-23, 'Numerical Solution and Parametric "
                  "Study' with Figs. 6 and 7 for the World Trade Center values, and Eqs. 31-41 "
                  "for the first integrals of the two phases",
        notes="The crush-down and crush-up equations, the trigger criterion, the dimensionless "
              "form and the first integrals of Eqs. 35 and 39 are built. The default run gives a "
              "collapse of 11.8 s against the 10.8 s the source states for its World Trade "
              "Center parameters; the crush-down phase alone takes 10.5 s, and the source does "
              "not say whether its figure is for the energy of 0.5 GN m a storey. The arrest at "
              "2.4 GN m, the rubble height, the transition between the two phases and the "
              "statement that every case of Fig. 6 stays under about twice the free fall are all "
              "reproduced. The energy potentials of Eqs. 24-30, the within-storey force history "
              "of Eq. 2 and the elastic-wave discussion are not built.",
    ),
    analytic=("collapse_crushing_force", "collapse_triggers", "collapse_free_fall_time",
              "collapse_rubble_height", "collapse_density", "collapse_mass",
              "collapse_dimensionless", "collapse_crush_down_constant",
              "collapse_crush_up_constant", "collapse_terminal_acceleration"),
    verification=(
        _T + "test_the_trigger_criterion",
        _T + "test_enough_crushing_energy_arrests_the_fall",
        _T + "test_the_collapse_is_a_little_slower_than_free_fall",
        _T + "test_the_two_phases_meet_where_the_rubble_reaches",
        _T + "test_the_crush_up_phase_conserves_its_first_integral",
        _T + "test_the_crush_down_phase_conserves_its_first_integral",
        _T + "test_crushing_energy_matters_more_than_compaction",
    ),
)

COLLAPSE_SPECS = (COLLAPSE,)
