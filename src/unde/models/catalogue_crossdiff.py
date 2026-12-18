"""Specification of the Shigesada-Kawasaki-Teramoto cross-diffusion model of
batch B07 (PM-574, engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import CrossDiffusionRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b07_crossdiff.py::"
_F6 = "Fig. 6 (beta21 = 10 panel) and Figs. 7-8"
_F8 = "Fig. 8"
_R: dict[str, Any] = {f"{k}_param": k for k in (
    "alpha1", "alpha2", "beta11", "beta12", "beta21", "beta22", "gamma1", "gamma2", "u_curv", "u_min", "length",
    "n1", "n2", "eps1", "eps2", "mu11", "mu12", "mu21", "mu22", "cells", "dt")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, *, origin: str = "source",
       lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason)


_G = "the figure captions give no gamma; 1 is chosen, as in the single-species flow of Eq. 10"
CROSSDIFF = ModelSpec(
    id="PM-574", name="Cross-diffusion", engine="E4",
    summary="Two species live along a valley-shaped habitat that both prefer the bottom of. Each spreads "
            "out at random and away from crowding, and one species also moves away from places where the "
            "other is dense. The pressure pushes the second species out of the first one's range, so the "
            "two end up living apart, and this lets competitors coexist.",
    rule=CrossDiffusionRule(**_R),
    variants={"competition": CrossDiffusionRule(**_R, competition=True)},
    substrates=("none",),
    params=(
        _p("alpha1", "alpha1", "random dispersal of species 1", 1.0, _F6),
        _p("alpha2", "alpha2", "random dispersal of species 2", 1.0, _F6),
        _p("beta11", "beta11", "dispersal of species 1 driven by its own density", 0.0, _F6),
        _p("beta12", "beta12", "dispersal of species 1 driven by species 2", 0.0, _F6),
        _p("beta21", "beta21", "dispersal of species 2 driven by species 1 (cross-diffusion)", 10.0, _F6),
        _p("beta22", "beta22", "dispersal of species 2 driven by its own density", 0.0, _F6),
        _p("gamma1", "gamma1", "pull of the habitat potential on species 1", 1.0, _G, origin="chosen"),
        _p("gamma2", "gamma2", "pull of the habitat potential on species 2", 1.0, _G, origin="chosen"),
        _p("u_curv", "c", "curvature of the potential U = c (x - x0)^2", 1.5, "Figs. 1 and 6-8"),
        _p("u_min", "x0", "position of the potential's minimum", 1.0, "Figs. 1 and 6-8"),
        _p("length", "L", "length of the habitat", 3.0, "Figs. 1 and 6-8 (x from 0 to 3)"),
        _p("n1", "N1", "total of species 1 (at the start, with competition)", 6.0, _F6 + "; Fig. 8a"),
        _p("n2", "N2", "total of species 2 (at the start, with competition)", 6.0, _F6 + "; Fig. 8a"),
        _p("eps1", "eps1", "growth rate of species 1 (competition variant)", 6.0, _F8),
        _p("eps2", "eps2", "growth rate of species 2 (competition variant)", 6.0, _F8),
        _p("mu11", "mu11", "competition within species 1", 1.4, _F8),
        _p("mu12", "mu12", "competition of species 2 on species 1", 2.8, _F8),
        _p("mu21", "mu21", "competition of species 1 on species 2", 2.8, _F8),
        _p("mu22", "mu22", "competition within species 2", 1.4, _F8),
        _p("cells", "n", "cells the habitat is cut into", 150, "fine enough that the stationary profiles "
           "change by less than 0.1% when the cells are doubled", origin="chosen", lower=10, upper=2000),
        _p("dt", "dt", "output step", 1.0, "one unit of time", origin="chosen"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/0022-5193(79)90258-3",
        implemented_from="N. Shigesada, K. Kawasaki and E. Teramoto, 'Spatial segregation of interacting "
                         "species', J. Theor. Biol. 79 (1979), a copy of the published article at wm.edu",
        url="https://doi.org/10.1016/0022-5193(79)90258-3",
        read="full",
        locations="Eqs. 10-17, 23-24, 26; Figs. 1, 6, 7, 8 and the text after Fig. 8",
        notes="The source gives no numerical method. The flows of Eq. 17 are taken in finite differences on "
              "equal cells and integrated implicitly. gamma is not given in the captions and is set to 1. "
              "The discrete two-patch model of Section 2 is not built. The source reports that the Fig. 8 "
              "pattern becomes unstable with eps, mu three times larger; this engine finds it stable from "
              "the same uniform start (a logged gap).",
    ),
    analytic=("shigesada_single_stationary", "shigesada_lyapunov", "shigesada_alpha_over_beta",
              "shigesada_pair_eq24"),
    verification=(
        _T + "test_single_species_stationary_state",
        _T + "test_lyapunov_function_decreases",
        _T + "test_alpha_over_beta_from_two_totals",
        _T + "test_two_species_eq_24",
        _T + "test_segregation_grows_with_cross_diffusion",
        _T + "test_coexistence_by_segregation",
    ),
)

CROSSDIFF_SPECS = (CROSSDIFF,)
