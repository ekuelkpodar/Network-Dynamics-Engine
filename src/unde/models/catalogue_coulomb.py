"""Specification of Coulomb stress transfer of batch B11 (PM-342, engine
E7).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import CoulombStressRule, ModelSpec, SourceRef
from ._b11 import p, wiring

_T = "tests/verification/test_b11_coulomb.py::"
_R = wiring("faults", "length", "stressing_rate", "stress_drop", "friction", "coupling",
            "background", "a_sigma", "dt", "duration")

COULOMB = ModelSpec(
    id="PM-342", name="Coulomb stress transfer", engine="E7",
    summary="How one earthquake makes the next more or less likely. When a fault slips, it "
            "relieves stress on itself but pushes and pulls on the rock around it, so some "
            "nearby faults are brought closer to breaking and others are pushed further "
            "away, into a stress shadow. The changes are small, a few bars, yet small "
            "earthquakes become far more frequent where stress rose and rarer in the "
            "shadows, before slowly returning to normal; large ruptures can follow one "
            "another along a fault like falling dominoes.",
    rule=CoulombStressRule(**_R),
    variants={"chain": CoulombStressRule(**_R, layout="chain"),
              "mainshock": CoulombStressRule(**_R, mainshock=True)},
    substrates=("none",),
    params=(
        p("faults", "N", "number of faults", 30.0, "thirty, a regional fault population",
          lower=1.0, upper=2000.0),
        p("length", "L", "length of each fault (km)", 20.0,
          "twenty kilometres, a magnitude-7 class rupture like Loma Prieta or Kobe",
          unit="km", lower=0.1, upper=1000.0),
        p("stressing_rate", "tau_dot", "rate at which faults are loaded (bar/yr)", 0.1,
          "0.1 bar per year, the source's typical stressing rate", origin="source",
          unit="bar/yr", lower=1e-6, upper=100.0),
        p("stress_drop", "Delta tau", "stress a rupture releases, and the Coulomb stress at "
          "which a fault fails (bar)", 30.0, "thirty bars; the source puts off-fault stress "
          "changes of a few bars at a few per cent of the mean stress drop", unit="bar",
          lower=1e-3, upper=1e4),
        p("friction", "mu'", "effective friction coefficient", 0.4,
          "0.4, the value the source uses for Kobe, Landers and Northridge", origin="source",
          upper=1.0),
        p("coupling", "c", "scale of the stress transfer (1 elastic, 0 none)", 1.0,
          "one, the elastic field itself; zero gives independent faults to compare with",
          upper=10.0),
        p("background", "r", "background rate of small shocks per fault (per year)", 10.0,
          "ten a year, enough to measure rate changes per fault", unit="1/yr",
          upper=1e6),
        p("a_sigma", "A sigma_n", "rate-and-state constitutive parameter times normal stress "
          "(bar)", 0.4343, "1/ln 10 bar, so that a 1-bar step raises the rate tenfold at once, "
          "as the source's Kobe regression gives for its window", unit="bar", lower=1e-4,
          upper=1e3),
        p("dt", "dt", "length of a step (years)", 1.0, "one year", unit="yr", lower=1e-6,
          upper=1e3),
        p("duration", "T", "length of the run (years)", 2000.0,
          "two thousand years, several seismic cycles of 300 years", unit="yr",
          lower=1e-6, upper=1e7),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/45144",
        implemented_from="R. S. Stein, 'The role of stress transfer in earthquake "
                         "occurrence', Nature 402 (1999) 605-609",
        url="https://doi.org/10.1038/45144",
        read="full",
        locations="'Coulomb failure stress' for Eq. 1, 'Stress change and seismicity rate "
                  "change' for stress triggers, shadows and antishocks (Figs. 2-5), "
                  "'Incorporating stress transfer into probabilistic hazard' for the time "
                  "advance, Dieterich's rate equation (Eq. 2, Fig. 3 inset, Fig. 6) and the "
                  "North Anatolian falling dominoes",
        substitute=False,
        notes="The copy read is a USGS staff copy of the Nature review. The review gives no "
              "formula for the stress field of a slipping fault; the plane-strain field of "
              "two edge dislocations at the fault ends (standard elasticity, map view, "
              "shear modulus 30 GPa, Poisson's ratio 0.25) is used, with slip = stress drop "
              "x length / shear modulus. Reproduced: Eq. 1 with stress increases beyond the "
              "fault tips and shadows alongside, a few bars at a fault length; Eq. 2 for the "
              "small-shock rate after a step, with antishocks where stress fell and recovery "
              "over t_a = A sigma_n / stressing rate; the time advance of 1 bar at 0.1 bar/yr "
              "(ten years); and clustering of large ruptures along a chain of faults. Not "
              "built: real fault geometry and slip models, dynamic and tidal stresses, "
              "viscoelastic relaxation, and the probability calculations for named faults. "
              "A sigma_n is chosen (1/ln 10 bar) rather than read from the Kobe regression, "
              "whose window and normalisation the review does not give.",
    ),
    analytic=("coulomb_change", "fault_stress", "resolved_coulomb", "dieterich_rate",
              "dieterich_mean_rate", "time_advance"),
    verification=(
        _T + "test_slip_raises_stress_off_the_tips_and_shadows_the_sides",
        _T + "test_small_shocks_follow_dieterichs_rate_equation",
        _T + "test_a_stress_step_advances_the_next_rupture",
        _T + "test_ruptures_cluster_along_a_chain_of_faults",
    ),
)

COULOMB_SPECS = (COULOMB,)
