"""Specification of the geomorphologic unit hydrograph of batch B05 (PM-380,
engine E3).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import GeomorphologicIUHRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b05_giuh.py::"
_F7 = "Fig. 7 (the Morovis basin, Puerto Rico)"
_R: dict[str, Any] = {"rb_param": "R_B", "ra_param": "R_A", "rl_param": "R_L", "length_param": "L_omega",
                      "velocity_param": "v", "dt_param": "dt"}

GIUH = ModelSpec(
    id="PM-380", name="Geomorphologic unit hydrograph", engine="E3",
    summary="Rain falls at once over a river basin. Each drop starts in a small, medium or large "
            "stream, waits a random time in each, and passes down the network to the outlet. The share "
            "of drops arriving at the outlet over time is the basin's response, set by how the streams "
            "branch and how fast the water flows.",
    rule=GeomorphologicIUHRule(**_R),
    substrates=("none",),
    params=(
        ParamSpec(name="R_B", symbol="R_B", meaning="bifurcation ratio (Horton)", lower=2.0, default=3.2,
                  default_origin="source", default_reason=_F7),
        ParamSpec(name="R_A", symbol="R_A", meaning="area ratio (Horton)", lower=1.0, default=5.0,
                  default_origin="source", default_reason=_F7),
        ParamSpec(name="R_L", symbol="R_L", meaning="length ratio (Horton)", lower=1.0, default=2.7,
                  default_origin="source", default_reason=_F7),
        ParamSpec(name="L_omega", symbol="L_Omega", meaning="mean length of the third-order stream (km)",
                  lower=0.0, default=21.6, default_origin="source", default_reason=_F7),
        ParamSpec(name="v", symbol="v", meaning="mean streamflow velocity (m/s)", lower=0.0, default=2.0,
                  default_origin="chosen", default_reason="inside the 0.5-6 m/s range the source studies"),
        ParamSpec(name="dt", symbol="Delta t", meaning="time step (hours)", lower=0.0, default=0.05,
                  default_origin="chosen", default_reason="fine against the hours the response lasts"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1029/wr015i006p01409",
        implemented_from="I. Rodriguez-Iturbe and J. B. Valdes, 'The geomorphologic structure of hydrologic "
                         "response', Water Resources Research (1979), a scan of the article from a course "
                         "reading list (read in full from the page images; the text layer is unreadable)",
        url="https://doi.org/10.1029/wr015i006p01409",
        read="full",
        locations="Eqs. (2)-(16) (semi-Markov framework, third-order Phi(t)); Eqs. (18)-(26) (theta(0), "
                  "p_12, p_13 from Horton ratios); Eqs. (27)-(33) (waiting times, two-stage third-order "
                  "stream, lambda_i = v / L_i); Figs. 5-8; Eqs. (34)-(45) (peak and time to peak)",
        notes="Only the third-order basin is built: the source gives its equations in full and states "
              "only the results for orders 4 and 5. The engine advances the state probabilities by the "
              "exact matrix exponential rather than the source's partial fractions.",
    ),
    analytic=("giuh_initial", "giuh_transitions", "giuh_rates", "giuh_generator", "giuh_iuh", "giuh_peak",
              "giuh_peak_regression", "giuh_phi14"),
    verification=(
        _T + "test_initial_and_transition_probabilities",
        _T + "test_partial_fractions_match_the_exponential",
        _T + "test_engine_follows_the_iuh",
        _T + "test_peak_scales_with_velocity",
        _T + "test_peak_regressions",
        _T + "test_figure_5_curves",
    ),
)

GIUH_SPECS = (GIUH,)
