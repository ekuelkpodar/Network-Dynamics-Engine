"""Specification of the Keller-Segel aggregation model of batch B07 (PM-331,
engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ChemotaxisAggregationRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b07_chemotaxis.py::"
_C = "the source gives no parameter values; a dimensionless choice with rho0 = 1 and k_bar = 1/4"
_R: dict[str, Any] = {f"{k}_param": k for k in ("a0", "delta", "d2", "d_rho", "k_max", "k_sat", "f0", "f1",
                                                 "length", "cells", "eps", "mode", "dt")}


def _p(name: str, symbol: str, meaning: str, default: float, *, lower: float = 0.0,
       upper: float | None = None, reason: str = _C) -> ParamSpec:
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper, default=default,
                     default_origin="chosen", default_reason=reason)


CHEMOTAXIS = ModelSpec(
    id="PM-331", name="Keller-Segel chemotaxis", engine="E4",
    summary="Slime-mould amoebae release a chemical attractant (acrasin) and crawl up its gradient, while "
            "an enzyme breaks the attractant down. When the pull of the gradient beats the amoebae's "
            "random spreading, a uniform layer of amoebae becomes unstable and they gather into clumps.",
    rule=ChemotaxisAggregationRule(**_R),
    substrates=("none",),
    params=(
        _p("a0", "a0", "mean amoeba density", 0.5),
        _p("delta", "delta", "chemotactic sensitivity (D1 = delta a / rho, Eq. 2.3)", 2.0,
           reason="chosen well above the onset value 0.70 of the default ring, so that clumps form"),
        _p("d2", "D2", "amoeba motility (random spreading)", 1.0),
        _p("d_rho", "D_rho", "acrasin diffusion coefficient", 1.0),
        _p("k_max", "k_max", "largest acrasin decay rate, eta0 k2 K (Eq. 3.4b)", 1.0),
        _p("k_sat", "K", "enzyme saturation constant (Eq. 3.4b)", 1.0),
        _p("f0", "f0", "acrasin made per amoeba", 1.0),
        _p("f1", "f1", "rise of acrasin production with the acrasin level, f'(rho)", 0.0,
           reason="the source leaves f general; constant production isolates the chemotactic term of Eq. 4.14"),
        _p("length", "L", "length of the ring", 20.0, reason="a ring holding a few unstable waves"),
        _p("cells", "n", "cells the ring is cut into", 128, lower=8, upper=4096,
           reason="fine enough for the growth rates of the unstable waves to within 0.1%"),
        _p("eps", "epsilon", "relative size of the starting perturbation", 0.01, upper=0.5,
           reason="small, so that the early growth follows the linear theory"),
        _p("mode", "m", "waves in the starting perturbation (0: random)", 0, upper=2048,
           reason="random, as the source assumes spontaneous perturbations"),
        _p("dt", "dt", "output step", 1.0, reason="one unit of time"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/0022-5193(70)90092-5",
        implemented_from="E. F. Keller and L. A. Segel, 'Initiation of slime mold aggregation viewed as an "
                         "instability', J. Theor. Biol. 26 (1970), a copy of the published article on a "
                         "course page at wm.edu",
        url="https://jxshix.people.wm.edu/2013-taiwan/Keller-Segel-1970-JTB.pdf",
        read="full",
        locations="Eqs. 2.2-2.3, 3.4-3.5 (the simplified model), 4.2 (uniform state), 4.5-4.14 (linear "
                  "stability), Appendix B (drops, Eq. B.4)",
        notes="The source gives no parameter values and no simulation; all defaults are chosen. The "
              "production f(rho) is taken linear, f0 + f1 rho. Eqs. 4.15-4.16, rewritten from 4.14 with "
              "4.2, drop the rho0 k'(rho0) part of k_bar and agree with 4.14 only when k' = 0; the engine "
              "uses 4.13-4.14. The source says long waves (q -> 0) always grow fastest; Eq. 4.11 gives "
              "growth rate 0 at q = 0 for the amoeba branch, so on a ring the fastest wave can be the second "
              "or third (the results report it). The domain is a 1D ring, not the source's plane or drop.",
    ),
    analytic=("keller_segel_equilibrium", "keller_segel_kbar", "keller_segel_growth_rate",
              "keller_segel_unstable", "keller_segel_drop_critical"),
    verification=(
        _T + "test_uniform_state",
        _T + "test_dispersion_relation",
        _T + "test_growth_rate_matches_eq_4_11",
        _T + "test_onset_condition",
        _T + "test_amoebae_clump_and_are_conserved",
        _T + "test_drop_condition",
    ),
)

CHEMOTAXIS_SPECS = (CHEMOTAXIS,)
