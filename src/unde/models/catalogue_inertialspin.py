"""Specification of the inertial spin model of batch B08 (PM-544, engine
E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import InertialSpinRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b08_inertialspin.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in ("count", "neighbours", "alignment", "inertia",
                                                "friction", "temperature", "speed", "density", "turn",
                                                "ramp", "spin0", "dt")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper, default=default,
                     default_origin=origin, default_reason=reason, **extra)


INERTIALSPIN = ModelSpec(
    id="PM-544", name="Inertial spin model", engine="E4",
    summary="A bird cannot change direction on the spot: it has to bank, and how fast it is turning "
            "carries over from one moment to the next. That carry-over is what lets one bird's turn "
            "travel through the flock as a wave at a definite speed, instead of dying out beside it, "
            "so the whole flock turns together and keeps its shape.",
    rule=InertialSpinRule(**_R),
    variants={"vicsek": InertialSpinRule(**_R, vicsek=True)},
    substrates=("none",),
    params=(
        _p("count", "N", "particles in the flock", 512,
           "N = 512, the size of the simulations of Section V", origin="source", lower=8, upper=2000),
        _p("neighbours", "n_c", "neighbours each particle aligns with", 6,
           "n_c = 6, the topological rule of Section V", origin="source", lower=1, upper=50),
        _p("alignment", "J", "strength of the alignment force", 0.8,
           "J = 0.8, as in Fig. 3", origin="source", upper=100.0),
        _p("inertia", "chi", "generalised inertia: resistance to changing the curvature of the path",
           1.25, "chi = 1.25, as in Fig. 3", origin="source", upper=1000.0),
        _p("friction", "eta", "friction that dissipates the spin", 0.3,
           "eta = 0.3, the underdamped case of Fig. 3c in which the flock turns as one", origin="source",
           upper=1000.0),
        _p("temperature", "T", "temperature: the ratio of noise to friction", 8e-5,
           "T = 8e-5, as in Section V, which keeps the polarisation above 0.95", origin="source",
           upper=1.0),
        _p("speed", "v0", "fixed speed of every particle", 0.1, "v0 = 0.1, as in Section V",
           origin="source", upper=100.0),
        _p("density", "rho", "particles per unit volume of the starting box", 1.0,
           "the source gives no density; one particle per unit volume makes the typical spacing of "
           "interacting neighbours about one", upper=100.0),
        _p("turn", "theta", "angle the initiator is turned through", 1.5707963267948966,
           "a quarter turn, the scale of the collective turns of Section V", unit="rad", upper=6.283185),
        _p("ramp", "t_r", "time the initiator takes to turn, which is also its settling time", 6.0,
           "about two periods of the alignment oscillation at the default J and chi, so the flock is "
           "settled before the turn and the turn is not instantaneous", unit="time", upper=1000.0),
        _p("spin0", "s0", "spin every particle starts with, about the axis across the flight", 0.0,
           "Section V starts every spin at zero, so the flock flies straight until the initiator "
           "turns", origin="source", upper=100.0),
        _p("dt", "dt", "integration step", 0.125,
           "0.1 sqrt(chi / J), the rule of Section V read with the inertia on top; it is a tenth of "
           "the alignment period and a fifth of the spin decay time at the defaults", unit="time",
           upper=10.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1007/s10955-014-1119-3",
        implemented_from="A. Cavagna, L. Del Castello, I. Giardina, T. Grigera, A. Jelic, S. Melillo, "
                         "T. Mora, L. Parisi, E. Silvestri, M. Viale and A. M. Walczak, 'Flocking and "
                         "turning: a new model for self-organized collective motion', Journal of "
                         "Statistical Physics 158 (2015) 601-627, the authors' arXiv copy (1403.1202v2)",
        url="https://arxiv.org/abs/1403.1202",
        read="full",
        locations="Sections II-V: the deterministic equations (Eqs. 22-25), the inertial spin model "
                  "with noise and dissipation (Eqs. 31-34), the Vicsek overdamped limit (Eq. 40), the "
                  "spin-wave dispersion law (Eqs. 47-53) and the simulations of Section V (Eqs. 54-57); "
                  "Figs. 3-4",
        notes="The model is built in three dimensions on the topological network of Section V, with the "
              "ramped initiator of Figs. 3-4 and the turning ranks and propagation curve of Fig. 4a. "
              "The hydrodynamic regime of Section IV A, the polarisation-based form of the speed "
              "(Eq. 59) and the comparison with the starling data of ref. 25 are not built. The "
              "source gives no starting positions or density.",
    ),
    analytic=("inertial_spin_speed", "inertial_spin_dispersion", "inertial_spin_scales",
              "inertial_spin_modes", "inertial_spin_overdamped_mode", "inertial_spin_underdamped_eta"),
    verification=(
        _T + "test_speed_and_perpendicular_spin_are_conserved",
        _T + "test_friction_damps_the_spin",
        _T + "test_dispersion_law_and_its_limits",
        _T + "test_only_the_underdamped_flock_turns_together",
        _T + "test_front_speed_follows_the_square_root_of_alignment_over_inertia",
        _T + "test_vicsek_limit_does_not_propagate_the_turn",
    ),
)

INERTIALSPIN_SPECS = (INERTIALSPIN,)
