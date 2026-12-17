"""Specification of the backgammon model of batch B02 (PM-473, engine E1, no
given network).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import BackgammonRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b02_backgammon.py::"

BACKGAMMON = ModelSpec(
    id="PM-473", name="Backgammon model", engine="E1",
    summary="Particles hop at random between boxes, and every empty box lowers the energy. At low "
            "temperature the particles gather into fewer and fewer boxes, but emptying the next box "
            "takes ever longer, because a box is emptied only when its last particle happens to "
            "leave. The slow relaxation comes from entropy, not from energy barriers.",
    rule=BackgammonRule(particles_param="N", temperature_param="T"),
    variants={"from-ground-state": BackgammonRule(particles_param="N", temperature_param="T",
                                                  start="ground")},
    substrates=("none",),
    params=(
        ParamSpec(name="N", symbol="N", meaning="number of particles, and of boxes", lower=2.0,
                  default=20_000.0, default_origin="source", source_symbol="N",
                  default_reason="Ritort 1995, Fig. 1: N = 20000"),
        ParamSpec(name="T", symbol="T", meaning="temperature; T = 0 accepts only moves that do not "
                  "raise the energy", lower=0.0, default=0.2, default_origin="chosen",
                  default_reason="the source runs anneals over a range of T; T = 0.2 is near the "
                                 "specific-heat maximum it reports (T about 0.20)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.75.1190",
        implemented_from="F. Ritort, 'Glassiness in a model without energy barriers', Phys. Rev. Lett. "
                         "75, 1190 (1995): the author's version arXiv:cond-mat/9504081v2 (all pages "
                         "read)",
        url="https://arxiv.org/pdf/cond-mat/9504081",
        read="full",
        locations="Eqs. (1) and (2) (the model); Eq. (8) and the text after it (statics); 'Dynamics of "
                  "the model' (Metropolis, sweeps of N trials; tau = 0.39 exp(0.67 N); Eq. 10); "
                  "Figs. 1 to 3",
        notes="The source does not say how a trial picks the new box; here it is drawn uniformly from "
              "all N boxes (a draw of the particle's own box changes nothing but counts as a trial). "
              "A run is at one fixed temperature: the source's slow anneals (Fig. 1) are sequences "
              "of such runs and are not built in. The variant 'from-ground-state' starts with all "
              "particles in one box, the start of the source's heating runs.",
    ),
    analytic=("backgammon_static_energy", "backgammon_ground_time", "backgammon_decay_time"),
    verification=(
        _T + "test_equilibrium_energy_matches_the_exact_statics",
        _T + "test_time_to_the_ground_state_grows_exponentially",
        _T + "test_energy_decay_at_zero_temperature_follows_eq_10",
        _T + "test_low_temperature_relaxation_is_slow",
    ),
)

BACKGAMMON_SPECS = (BACKGAMMON,)
