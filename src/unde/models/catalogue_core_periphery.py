"""Specification of the core-periphery model of batch B10 (PM-422,
engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import CorePeripheryRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b10_core_periphery.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in (
    "manufacturing", "elasticity", "transport", "speed", "start", "rounds", "damping",
    "floor", "step", "block")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


CORE_PERIPHERY = ModelSpec(
    id="PM-422", name="Core-periphery agglomeration", engine="E4",
    summary="Two regions, farmers who cannot move and factory workers who can. Factories want "
            "to sit where the customers are, and the customers are the factory workers, so a "
            "region that gets ahead pulls further ahead. Against that stands competition for "
            "the local farmers' custom. Which force wins is settled by three numbers: the share "
            "spent on manufactures, the economies of scale and how much of a shipment survives "
            "the journey.",
    rule=CorePeripheryRule(**_R),
    variants={"nominal_wages": CorePeripheryRule(**_R, nominal_wages=True)},
    substrates=("none",),
    params=(
        _p("manufacturing", "mu", "share of spending that goes on manufactures", 0.3,
           "mu = 0.3, the value of the source's Fig. 1", origin="source", upper=0.999),
        _p("elasticity", "sigma", "elasticity of substitution between varieties", 4.0,
           "sigma = 4, the value of the source's Fig. 1; it is also the inverse index of "
           "economies of scale", origin="source", lower=1.001, upper=100.0),
        _p("transport", "tau", "fraction of a shipment that arrives", 0.75,
           "tau = 0.75, the low-transport-cost case of Fig. 1, where the regions pull apart; "
           "the figure's other case is 0.5, where they converge", origin="source", lower=1e-6,
           upper=1.0),
        _p("speed", "gamma", "how fast workers chase the higher real wage", 1.0,
           "one: the source gives no dynamics, only the direction of movement, so the speed is "
           "a unit of time rather than a parameter of the model", lower=1e-9, upper=1e6),
        _p("start", "f_0", "share of the workers in region one at the start", 0.52,
           "just off the even split, so that the run shows which way the balance tips",
           upper=1.0),
        _p("rounds", "n_solve", "iterations used to settle the short-run wages", 200.0,
           "two hundred; the fixed point of Eqs. 11-16 is reached in about fifty",
           lower=1.0, upper=1e6),
        _p("damping", "theta", "damping of that iteration", 0.3,
           "three tenths, which keeps the iteration from oscillating at low transport costs",
           lower=1e-6, upper=1.0),
        _p("floor", "epsilon", "margin the share is held inside", 0.001,
           "a thousandth: the short-run system is undefined when a region has no workers at "
           "all, so the run stops a thousandth short of it", lower=1e-9, upper=0.499),
        _p("step", "dt", "integration step", 0.5, "half a unit of time", unit="time",
           lower=1e-6, upper=1e3),
        _p("block", "block", "time between recorded rows", 1.0, "one unit of time",
           unit="time", lower=1e-6, upper=1e3),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1086/261763",
        implemented_from="P. Krugman, 'Increasing Returns and Economic Geography', Journal of "
                         "Political Economy 99 (1991) 483-499, the copy posted by the Stone "
                         "Center on Socio-Economic Inequality at the City University of New "
                         "York",
        url="https://stonecenter.gc.cuny.edu/files/2020/04/Krugman-1991-Increasing-Returns-and-Economic-Geography.pdf",
        read="full",
        locations="Section II for the model (Eqs. 1-9), Section III for the short-run system "
                  "(Eqs. 10-16), the price indices (Eqs. 17-18), the real wages (Eqs. 19-20) "
                  "and Fig. 1, and Section IV for the defecting firm and the index v of Eqs. "
                  "21-27",
        notes="The short-run system, the price indices, the real wages and the defection index "
              "are built, and the model reproduces Fig. 1 exactly: at sigma = 4 and mu = 0.3 "
              "the relative real wage falls with the share of workers when a quarter of a "
              "shipment is lost in transit and rises when only a tenth is, so the regions "
              "converge in the first case and pull apart in the second. The source has no "
              "dynamics of its own: it says only that workers move towards the higher real "
              "wage, so the replicator form used here is a choice, and the speed is a unit of "
              "time rather than a parameter of the source. Section V, which works out the "
              "boundary between the regimes in the three parameters analytically with Eqs. "
              "28-33 and draws it in Fig. 3, is built only to the extent of Eq. 27 and the "
              "transport cost at which v passes one, found here by bisection rather than by "
              "the source's expansion. The source's own numerical solution of Fig. 1 is "
              "matched to the three digits the figure can be read to.",
    ),
    analytic=("core_periphery_spending_ratios", "core_periphery_incomes", "core_periphery_wages",
              "core_periphery_price_index", "core_periphery_real_wage",
              "core_periphery_real_wages", "core_periphery_defection_sales",
              "core_periphery_defection_index", "core_periphery_defection_slope",
              "core_periphery_concentration_holds", "core_periphery_sustain_point"),
    verification=(
        _T + "test_the_short_run_is_symmetric_when_the_workers_are_split_evenly",
        _T + "test_the_relative_real_wage_reproduces_figure_one",
        _T + "test_high_transport_costs_bring_the_regions_together",
        _T + "test_low_transport_costs_pull_a_core_away_from_a_periphery",
        _T + "test_the_defecting_firm_decides_whether_a_core_can_hold",
    ),
)

CORE_PERIPHERY_SPECS = (CORE_PERIPHERY,)
