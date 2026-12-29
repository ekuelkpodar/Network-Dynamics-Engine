"""Specification of store-carry-forward vehicular messaging of batch B15
(PM-482, engine E9).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, SourceRef, VehicularMessageRule
from ._b15 import p, wiring

_T = "tests/verification/test_b15_dtn.py::"
_R = wiring("east", "west", "range", "speed", "radio", "vehicles", "horizon")

VEHICULAR_MESSAGE = ModelSpec(
    id="PM-482", name="Store-carry-forward message propagation", engine="E9",
    summary="Cars drive both ways along a highway and pass messages by radio to any car "
            "within range, whichever way it is going. A message heading east jumps along "
            "chains of nearby cars at radio speed; when the chain breaks, the car holding it "
            "carries it at driving speed until oncoming traffic fills the gap. Below a "
            "critical traffic density the message moves no faster than the cars; above it, "
            "its speed climbs quickly towards radio speed.",
    rule=VehicularMessageRule(**_R),
    substrates=("none",),
    params=(
        p("east", "lambda_e", "eastbound traffic density", 15.0,
          "15 vehicles/km, between the light (10) and medium (25-40) densities of "
          "Section 1", unit="vehicles/km", lower=1e-3, upper=1000.0),
        p("west", "lambda_w", "westbound traffic density", 15.0,
          "the same as eastbound, as in the source's Fig. 5", unit="vehicles/km",
          lower=1e-3, upper=1000.0),
        p("range", "R", "radio range", 125.0, "125 m, the source's Section 5 value",
          origin="source", unit="m", lower=1e-3, upper=1e5),
        p("speed", "v", "speed of every vehicle", 20.0, "20 m/s, the source's Section 5 value",
          origin="source", unit="m/s", lower=1e-3, upper=1e3),
        p("radio", "v_radio", "multihop radio propagation speed (0: instantaneous)", 1000.0,
          "1000 m/s, the source's Section 5 value", origin="source", unit="m/s",
          lower=0.0, upper=1e9),
        p("vehicles", "N", "eastbound vehicles the message must pass", 10000.0,
          "10,000, as in each of the source's simulation runs", origin="source",
          lower=1.0, upper=1e6),
        p("horizon", "H", "longest wait, in km of westbound traffic sliding past, before the "
          "run stops", 20000.0,
          "20,000 km, so that only densities in regime I (where the expected wait is "
          "infinite) reach it", unit="km", lower=1e-3, upper=1e8),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/tits.2011.2168954",
        implemented_from="A. Agarwal, D. Starobinski and T. D. C. Little, 'Phase transition "
                         "of message propagation speed in delay-tolerant vehicular networks', "
                         "MCL Technical Report 08-14-2011, Boston University (the authors' "
                         "version of IEEE Trans. Intell. Transp. Syst. 13(1) (2012) 249-263)",
        url="https://doi.org/10.1109/tits.2011.2168954",
        read="full",
        locations="Section 4.1 (model, Eqs. 1-5), Sections 4.2-4.5 and Appendix A (bounds, "
                  "Theorems 4.3 and 4.4), Section 4.7 (regimes, Fig. 4), Section 5 (Figs. "
                  "5 and 8)",
        substitute=False,
        notes="Ekue approved building from the authors' technical report on a card "
              "(2026-12-29); its footnote names the published article. The simulation "
              "follows Section 4.1 without the discretization, like the source's Section 5 "
              "simulator, whose code is not given. The approximation of Section 4.6 (Eqs. "
              "39-40, derived in a thesis) is not implemented (REGISTRY_ISSUES 40.B).",
    ),
    analytic=("dtn_regime", "dtn_speed_bound", "dtn_phase_distances",
              "dtn_disconnect_probability"),
    verification=(
        _T + "test_bounds_enclose_the_simulated_speed",
        _T + "test_regime_one_gives_no_gain",
        _T + "test_dense_traffic_reaches_radio_speed",
        _T + "test_speed_rises_with_density_figure_5",
        _T + "test_more_mobility_helps_figure_8",
        _T + "test_disconnect_probability_closed_forms",
    ),
)

DTN_SPECS = (VEHICULAR_MESSAGE,)
