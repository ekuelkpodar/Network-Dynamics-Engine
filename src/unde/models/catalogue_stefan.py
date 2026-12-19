"""Specification of Stefan's ice-growth problem of batch B08 (PM-538,
engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, SourceRef, StefanIceRule

_T = "tests/verification/test_b08_stefan.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in ("conductivity", "specific_heat", "density", "latent",
                                                "cold", "season", "start", "cells", "dt")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


STEFAN = ModelSpec(
    id="PM-538", name="Stefan moving-boundary problem", engine="E4",
    summary="Ice grows downwards only as fast as the cold can escape upwards through the ice already "
            "there, so the layer gets slower as it thickens and its depth follows the square root of "
            "the cold the winter has delivered so far, whatever order the cold days came in.",
    rule=StefanIceRule(**_R),
    variants={"winter": StefanIceRule(**_R, winter=True)},
    substrates=("none",),
    params=(
        _p("conductivity", "K", "heat conduction of the ice", 0.0042,
           "the value Stefan reads back out of the polar growth measurements, in centimetre and "
           "second units", origin="source", unit="cal/(cm s deg)", upper=1.0),
        _p("specific_heat", "c", "specific heat of the ice", 0.5, "c = 0.5, as the source states",
           origin="source", unit="cal/(g deg)", upper=10.0),
        _p("density", "rho", "specific weight of the ice", 0.9090909090909091,
           "rho = 10/11, the value the source uses with the measurements", origin="source",
           unit="g/cm3", upper=10.0),
        _p("latent", "lambda", "latent heat of freezing", 79.0, "lambda = 79, as the source states",
           origin="source", unit="cal/g", upper=1000.0),
        _p("cold", "a", "degrees the surface is held below freezing", 10.0,
           "a winter surface cold within the range the source discusses, which reaches 30 degrees",
           unit="deg", upper=100.0),
        _p("season", "t_w", "length of the winter in the winter variant", 15552000.0,
           "a hundred and eighty days, the span over which the polar measurements run", unit="s",
           upper=1e9),
        _p("start", "h0", "thickness the layer starts with", 5.0,
           "the equations are singular at zero thickness; five centimetres is small against the "
           "metre the layer reaches and is forgotten as the similarity solution takes over",
           unit="cm", upper=1000.0),
        _p("cells", "n", "cells across the layer", 20,
           "enough for the second difference in Eq. 5 to be accurate to a tenth of a percent in the "
           "growth constant", lower=4, upper=400),
        _p("dt", "dt", "time between recorded steps", 3600.0,
           "one hour; the engine takes shorter sub-steps where the explicit scheme needs them",
           unit="s", upper=1e7),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1002/andp.18912780206",
        implemented_from="J. Stefan, 'Ueber die Theorie der Eisbildung, insbesondere ueber die "
                         "Eisbildung im Polarmeere', Annalen der Physik 278 (1891) 269-286, the scan "
                         "in the Internet Archive's collection of pre-1909 Crossref-registered "
                         "articles",
        url="https://doi.org/10.1002/andp.18912780206",
        read="full",
        locations="The whole paper: the elementary derivation with a straight temperature profile "
                  "(Eqs. 1-2), the cold-sum form (Eq. 3) and its correction (Eq. 4), the polar "
                  "measurements and the conductivity read back from them, and the exact treatment at "
                  "the end (Eqs. 5-13)",
        notes="The moving-boundary problem of Eqs. 5-6 is solved numerically, with a steady surface "
              "cold and with a winter that rises and falls. The source's own tables of the polar "
              "observations, its separate treatment of the period of falling cold and the second "
              "closed-form solution of Eqs. 12-13 are not built. The displayed formulas are lost "
              "from the text layer of this scan; what is built is the form whose first and second "
              "approximations are the ones the source states in words, which also reproduces its "
              "figures of 6 and 3 percent and its conductivity of 0.0042 (see docs/REGISTRY_ISSUES.md).",
    ),
    analytic=("stefan_coefficient", "stefan_thickness", "stefan_conductivity_from_coefficient",
              "stefan_residual", "stefan_growth_constant", "stefan_second_approximation",
              "stefan_exact_thickness"),
    verification=(
        _T + "test_thickness_follows_the_square_root_of_the_cold_sum",
        _T + "test_growth_constant_solves_the_exact_equation",
        _T + "test_straight_profile_overstates_by_six_percent_at_thirty_degrees",
        _T + "test_conductivity_read_back_from_the_polar_growth",
        _T + "test_a_winter_that_rises_and_falls_follows_the_cold_sum",
        _T + "test_the_gradient_is_steeper_at_the_surface_than_at_the_face",
    ),
)

STEFAN_SPECS = (STEFAN,)
