"""Specification of Foschini and Miljanic's distributed power control of
batch B05 (PM-558, engine E3).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, PowerControlRule, SourceRef

_T = "tests/verification/test_b05_power_control.py::"
_R: dict[str, Any] = {"users_param": "J", "target_param": "rho_db", "step_param": "beta",
                      "noise_param": "nu_db", "decay_param": "gamma", "shadow_param": "sigma_db",
                      "max_power_param": "p_max"}
_SEC4 = "the value of the source's numerical example (Sec. IV)"

POWER_CONTROL = ModelSpec(
    id="PM-558", name="Distributed power control", engine="E3",
    summary="Mobile users sharing a radio channel each need a minimum signal-to-interference ratio. Every "
            "user simply resets its own power to what it would need if the others stayed put. Although "
            "everyone changes at once, the powers settle on the lowest setting that serves all users "
            "whenever such a setting exists.",
    rule=PowerControlRule(**_R),
    substrates=("none",),
    params=(
        ParamSpec(name="J", symbol="J", meaning="number of users sharing the channel", lower=1.0, upper=64.0,
                  default=6.0, default_origin="source", default_reason=_SEC4),
        ParamSpec(name="rho_db", symbol="rho", meaning="required signal-to-interference ratio, in dB",
                  default=12.0, default_origin="source", default_reason=_SEC4),
        ParamSpec(name="beta", symbol="beta", meaning="step size of Eq. (13a)", lower=0.0, upper=2.0,
                  default=1.0, default_origin="source",
                  default_reason="the largest step that converges whatever the gains (Sec. III.B)"),
        ParamSpec(name="nu_db", symbol="nu", meaning="receiver noise, in dB relative to the maximum "
                                                     "transmitter power", default=-100.0,
                  default_origin="source", default_reason=_SEC4),
        ParamSpec(name="gamma", symbol="gamma", meaning="exponent of the decay of the gain with distance",
                  lower=0.0, default=4.0, default_origin="source", default_reason=_SEC4),
        ParamSpec(name="sigma_db", symbol="sigma", meaning="standard deviation of the shadow fading, in dB",
                  lower=0.0, default=8.0, default_origin="source", default_reason=_SEC4),
        ParamSpec(name="p_max", symbol="p_max", meaning="largest transmitter power (0 for no limit)", lower=0.0,
                  default=1.0, default_origin="source",
                  default_reason="Sec. IV states the noise relative to the maximum allowable power, taken as 1"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/25.260747",
        implemented_from="G. J. Foschini and Z. Miljanic, 'A simple distributed autonomous power control "
                         "algorithm and its convergence', IEEE Trans. Veh. Technol. (1993), a copy of the "
                         "published article kept for a University of Delaware course (all 6 pages read)",
        url="https://www.eecis.udel.edu/~cshen/Power/Papers/00260747.pdf",
        read="full",
        locations="Sec. II (notation); Sec. III.A (Eqs. 1-12); Sec. III.B (Eqs. 13-18, the universal beta = 1, "
                  "the two-user case); Sec. IV (numerical example, Fig. 1)",
        notes="The layout of Sec. IV uses hexagonal cells; the engine uses square cells of side 1 on an 8 x 8 "
              "torus and assigns each arriving user to the free base with the strongest gain (the source: "
              "the strongest signal-to-interference ratio at arrival). The source's 'received power cannot "
              "exhibit gain' is read as a gain of at most 1. Only the down-link is simulated.",
    ),
    analytic=("fm_matrices", "fm_target", "fm_sir", "fm_step", "fm_rate", "fm_two_user_eigenvalues"),
    verification=(
        _T + "test_two_user_case",
        _T + "test_beta_one_converges_whenever_the_genie_can",
        _T + "test_error_shrinks_by_the_eigenvalue_modulus",
        _T + "test_infeasible_powers_grow",
        _T + "test_larger_step_converges_faster",
    ),
)

POWER_CONTROL_SPECS = (POWER_CONTROL,)
