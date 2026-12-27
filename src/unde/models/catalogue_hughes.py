"""Specification of Hughes' continuum crowd of batch B13 (PM-324, engine E13).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import HughesCrowdRule, ModelSpec, SourceRef
from ._b13 import p, wiring

_T = "tests/verification/test_b13_hughes.py::"
_R = wiring("speed", "slope", "rho_trans", "rho_crit", "rho_max", "inflow", "pulse", "length",
            "width", "radius", "cell", "duration", "steps", "cfl")

HUGHES = ModelSpec(
    id="PM-324", name="Hughes crowd flow", engine="E13",
    summary="A dense crowd treated as a continuous fluid of people. Everyone walks at a speed set "
            "by how crowded it is around them, and heads the way that gets them to the goal "
            "soonest, judged on the crowd as it is now. Crowding slows the direct route, so "
            "people spread out over slower but emptier ones, and changes in the crowd travel as "
            "waves: downstream in a thin, fast crowd, upstream in a dense, slow one. The built-in "
            "floors are a corridor, a pillar to walk around, and a pillar that is the goal, as on "
            "the Jamarat Bridge near Mecca.",
    rule=HughesCrowdRule(**_R),
    variants={
        "around_pillar": HughesCrowdRule(**_R, scenario="around_pillar", law="piecewise"),
        "corridor": HughesCrowdRule(**_R, scenario="corridor"),
        "corridor_piecewise": HughesCrowdRule(**_R, scenario="corridor", law="piecewise"),
        "discomfort": HughesCrowdRule(**_R, law="piecewise", discomfort=True),
        "discomfort_as_printed": HughesCrowdRule(**_R, law="piecewise", discomfort=True,
                                                 discomfort_as_printed=True),
    },
    substrates=("none",),
    params=(
        p("speed", "A", "free walking speed", 1.4, "1.4 m/s, the source's typical value "
          "(Section 3, from Pushkarev and Zupan)", origin="source", unit="m/s", lower=1e-6,
          upper=10.0),
        p("slope", "B", "fall of speed per unit density in the linear law f = A - B rho", 0.25,
          "0.25 m^3/s, the source's typical value (Section 3)", origin="source", unit="m^3/s",
          lower=1e-6, upper=10.0),
        p("rho_trans", "rho_trans", "density up to which people walk at the free speed "
          "(three-part law, Eq. 6.2)", 0.8, "0.8 per m^2, the source's typical value",
          origin="source", unit="1/m^2", lower=1e-6, upper=20.0),
        p("rho_crit", "rho_crit", "density of the largest flow (three-part law)", 2.8,
          "2.8 per m^2, the source's typical value", origin="source", unit="1/m^2", lower=1e-6,
          upper=20.0),
        p("rho_max", "rho_max", "jam density, where walking stops (three-part law)", 5.0,
          "5.0 per m^2, the source's typical value", origin="source", unit="1/m^2", lower=1e-6,
          upper=20.0),
        p("inflow", "rho_in", "density of the crowd entering at the left edge (and filling the "
          "floor at the start)", 0.2, "0.2 per m^2, a light flow whose largest density at the "
          "barrier is about 1 per m^2, as in the source's Fig. 4b", unit="1/m^2", upper=20.0),
        p("pulse", "delta rho", "density added at the start in a strip a tenth of the floor "
          "long, from 30% to 40% of the way along", 0.0, "none", unit="1/m^2", upper=20.0),
        p("length", "L", "length of the floor in the walking direction", 50.0,
          "50 m, a square floor across the 50 m bridge as in Fig. 4", unit="m", lower=1e-6,
          upper=5000.0),
        p("width", "W", "width of the floor", 50.0, "50 m, the bridge's width (Section 5)",
          unit="m", lower=1e-6, upper=5000.0),
        p("radius", "R", "radius of the pillar's barrier", 7.5, "0.15 of the width, the "
          "source's barrier (Section 5)", origin="source", unit="m", lower=0.0, upper=2500.0),
        p("cell", "h", "side of a grid cell", 1.0, "1 m, a 50 by 50 grid (the source used 21 by "
          "21)", unit="m", lower=1e-3, upper=100.0),
        p("duration", "T", "length of the run", 200.0, "200 s, enough for the light flow to "
          "settle", unit="s", lower=1e-6, upper=1e6),
        p("steps", "steps", "recording points", 50.0, "fifty", lower=1.0, upper=1e5),
        p("cfl", "cfl", "Courant number of the time step", 0.8, "0.8", lower=1e-3, upper=1.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/s0191-2615(01)00015-7",
        implemented_from="R. L. Hughes, 'A continuum theory for the flow of pedestrians', "
                         "Transp. Res. B 36 (2002) 507-535",
        url="https://doi.org/10.1016/s0191-2615(01)00015-7",
        read="full",
        locations="Section 2 (Hypotheses 1-3, Eqs. 2.1-2.5b), Section 3 (Eqs. 3.1-3.13: linear "
                  "law, conjugate states, the curved passage, wave directions), Section 4 "
                  "(several pedestrian types, Eqs. 4.1-4.13), Section 5 and Fig. 4 (Jamarat "
                  "pillar), Section 6 (Eqs. 6.1-6.3), Sections 7-8 (conformal invariance, flow "
                  "round a pillar, Eqs. 8.1-8.13)",
        substitute=False,
        notes="Read from a copy of the publisher's PDF posted on GitHub "
              "(arushraju.github.io/Crowd-Dynamics); one page carries a reader's typed note, "
              "which was ignored. The source gives no numerical scheme beyond 'a finite-difference "
              "method' on a 21 by 21 grid; fast marching for the potential and a Lax-Friedrichs "
              "update are chosen here. Hypothesis 3 makes people minimise travel time times "
              "g(rho), which puts g/f in the potential, but Eqs. (2.4)-(2.5b) print g f = "
              "1/|grad phi|, which would draw people into dense regions; the default follows "
              "the hypothesis and a variant follows the print. Several pedestrian types "
              "(Section 4, Fig. 4c-d) and the free-streamline solutions of Sections 9-10 are "
              "not built.",
    ),
    analytic=("hughes_capacity", "hughes_conjugate_densities", "hughes_linear_wave_speed",
              "hughes_curved_passage_constants", "hughes_curved_passage_density",
              "hughes_pillar_density", "hughes_pillar_potential"),
    verification=(
        _T + "test_corridor_carries_at_most_the_capacity",
        _T + "test_disturbances_travel_with_the_regime",
        _T + "test_density_round_a_pillar_matches_the_conformal_solution",
        _T + "test_light_flow_crowds_the_approach_side_of_the_pillar",
        _T + "test_curved_passage_profile",
    ),
)

HUGHES_SPECS = (HUGHES,)
