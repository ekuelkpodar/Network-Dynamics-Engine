"""Specification of the quorum-sensing model of batch B09 (PM-330,
engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, QuorumSensingRule, SourceRef

_T = "tests/verification/test_b09_quorum.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in ("v_a", "k_half", "a0", "delta", "k_e", "k_a", "rho",
                                                "thickness", "alpha", "growth_rate",
                                                "final_thickness", "reset_time", "reset_thickness",
                                                "start", "cells", "block")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper, default=default,
                     default_origin=origin, default_reason=reason, **extra)


QUORUM = ModelSpec(
    id="PM-330", name="Quorum sensing", engine="E4",
    summary="Bacteria make a signal molecule and let it leak away. Packed closely enough, the leak "
            "backs up, the signal builds, and its own production switches on. The switch is not "
            "easily undone: a colony that has turned on keeps making the signal even after it "
            "thins out again.",
    rule=QuorumSensingRule(**_R),
    variants={"well-mixed": QuorumSensingRule(**_R, well_mixed=True),
              "growing-colony": QuorumSensingRule(**_R, growing=True)},
    substrates=("none",),
    params=(
        _p("v_a", "V_A", "largest autocatalytic production rate of autoinducer", 1.0,
           "V_A = 1.0 in Figs. 3 and 9-13", origin="source", upper=1000.0),
        _p("k_half", "K_A", "half-saturation constant of that production", 1.0,
           "K_A = 1.0 throughout", origin="source", upper=1000.0),
        _p("a0", "A_0", "nominal production that runs whatever the signal", 0.05,
           "A_0 = 0.05 throughout", origin="source", upper=100.0),
        _p("delta", "delta", "conductance of the cell membrane for autoinducer", 0.1,
           "delta = 0.1 in Figs. 9-13; Fig. 3 uses 0.5", origin="source", upper=100.0),
        _p("k_e", "k_E", "decay of autoinducer outside the cells", 0.1,
           "k_E = 0.1 throughout; too large a value stops the switch", origin="source",
           upper=100.0),
        _p("k_a", "k_A", "decay of autoinducer inside a cell", 0.2,
           "k_A = 0.2 in Figs. 9-13; Fig. 3 uses 0.02", origin="source", upper=100.0),
        _p("rho", "rho", "volume fraction taken up by the cells", 0.3,
           "rho = 0.3, the density of Figs. 10-13", origin="source", upper=0.999),
        _p("thickness", "L", "thickness of the layer of cells", 2.0,
           "L = 2.0, the thickness of Fig. 10", origin="source", upper=1000.0),
        _p("alpha", "alpha", "mass transfer from the top of the layer into the bulk", 1.0,
           "alpha = 1.0 in Figs. 10-13", origin="source", upper=1000.0),
        _p("growth_rate", "kappa", "rate at which the layer approaches its final thickness", 0.04,
           "kappa = 0.04 in Eq. 45", origin="source", upper=100.0),
        _p("final_thickness", "L_f", "thickness the growing layer heads for", 3.0,
           "L_f = 3 in Eq. 45", origin="source", upper=1000.0),
        _p("reset_time", "t_reset", "time of a detachment event; zero means none", 0.0,
           "no detachment by default; Fig. 13 sheds the layer at t = 180", upper=100000.0),
        _p("reset_thickness", "L_reset", "thickness left behind by that detachment", 2.0,
           "Fig. 13 resets the thickness to 2, two thirds of the final thickness", origin="source",
           upper=1000.0),
        _p("start", "A(0)", "autoinducer, inside and out, at the start", 0.0,
           "Figs. 12 and 13 start from zero everywhere", origin="source", upper=1000.0),
        _p("cells", "n", "grid points across the layer", 101.0,
           "a hundred intervals across the layer; the switch density moves by less than a percent "
           "when the grid is doubled", lower=3.0, upper=5001.0),
        _p("block", "block", "time between recorded rows", 0.5,
           "half a time unit a row, which is short against the hundreds of units the colony takes "
           "to switch", upper=1000.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1006/bulm.2000.0205",
        implemented_from="J. D. Dockery and J. P. Keener, 'A mathematical model for quorum sensing "
                         "in Pseudomonas aeruginosa', Bulletin of Mathematical Biology 63 (2001) "
                         "95-116, the second author's copy at the University of Utah",
        url="https://www.math.utah.edu/~keener/pubs/papers/bulm0205.pdf",
        read="full",
        locations="Section 2 for the biochemistry and its reduction (Eqs. 1-22, Figs. 2 and 3), "
                  "Section 3 for the biofilm equations and their boundary conditions "
                  "(Eqs. 23-34, Figs. 7-10), Section 5 for the growing colony and the detachment "
                  "event (Eq. 45, Figs. 12 and 13)",
        notes="The one-variable well-mixed model, the biofilm equations with their boundary "
              "conditions, the growing layer and the detachment event are built, and the "
              "two-variable model of Eqs. 20-21 is solved analytically. The phase-plane "
              "construction of the steady states (Eqs. 29-34) and the comparison principle of "
              "Section 4 are not built.",
    ),
    analytic=("qs_decay", "qs_production", "qs_steady_states", "qs_is_bistable",
              "qs_switch_densities", "qs_two_variable_steady_states", "qs_external"),
    verification=(
        _T + "test_density_switches_production_on",
        _T + "test_two_variable_model_has_three_states",
        _T + "test_hysteresis_in_density",
        _T + "test_thicker_layers_switch_on",
        _T + "test_growing_colony_switches_after_a_lag",
        _T + "test_detachment_does_not_switch_it_off",
    ),
)

QUORUM_SPECS = (QUORUM,)
