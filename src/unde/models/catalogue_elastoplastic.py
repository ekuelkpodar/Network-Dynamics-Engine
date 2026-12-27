"""Specification of the elastoplastic model of batch B11 (PM-351, engine E7).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ElastoplasticRule, ModelSpec, SourceRef
from ._b11 import p, wiring

_T = "tests/verification/test_b11_elastoplastic.py::"
_R = wiring("size", "shear_modulus", "yield_stress", "disorder", "plastic_strain",
            "shear_rate", "dt", "duration")

ELASTOPLASTIC = ModelSpec(
    id="PM-351", name="Elastoplastic model", engine="E7",
    summary="How a soft solid such as a foam, an emulsion or a paste flows once it is "
            "sheared hard enough. The material is a grid of small elastic regions that store "
            "stress as it is sheared; when a region's stress passes its yield point it "
            "rearranges, giving up its stress. That stress does not vanish: it is pushed "
            "onto the rest of the material in a four-leafed pattern, loading regions along "
            "the shear directions and unloading those on the diagonals, so one "
            "rearrangement can set off others in an avalanche while the average stress "
            "settles at a flow stress.",
    rule=ElastoplasticRule(**_R),
    variants={"uniform_redistribution": ElastoplasticRule(**_R, redistribution="uniform")},
    substrates=("none",),
    params=(
        p("size", "L", "side of the periodic lattice (sites)", 64.0,
          "64, a 4096-site box that runs in seconds", lower=2.0, upper=1024.0),
        p("shear_modulus", "mu", "shear modulus", 1.0, "one, the unit of stress",
          lower=1e-9, upper=1e9),
        p("yield_stress", "sigma_y", "mean local yield threshold", 1.0,
          "one, in units of the shear modulus", lower=1e-9, upper=1e9),
        p("disorder", "w", "relative spread of the yield thresholds (uniform within "
          "sigma_y (1 +- w))", 0.3, "thirty per cent, a disordered amorphous material",
          upper=0.99),
        p("plastic_strain", "eps0", "plastic shear strain of one event (per site area)", 0.5,
          "one half, so that a site gives up about two thirds of the mean yield stress "
          "when it yields", lower=1e-9, upper=100.0),
        p("shear_rate", "gamma_dot", "applied shear rate", 0.001,
          "10^-3; events are resolved within a step, so only gamma_dot dt matters",
          lower=1e-12, upper=1e6),
        p("dt", "dt", "length of a step", 0.2,
          "0.2, a strain step of 2 x 10^-4, small against the threshold spread",
          lower=1e-12, upper=1e6),
        p("duration", "T", "length of the run", 3000.0,
          "3000, a shear strain of 3, well past yielding", lower=1e-12, upper=1e12),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1140/epje/i2004-10054-8",
        implemented_from="G. Picard, A. Ajdari, F. Lequeux and L. Bocquet, 'Elastic "
                         "consequences of a single plastic event: a step towards the "
                         "microscopic modeling of the flow of yield stress fluids', Eur. "
                         "Phys. J. E 15 (2004) 371-381",
        url="https://arxiv.org/abs/cond-mat/0403647",
        read="full",
        locations="Sec. II for the elastoplastic stress (Eqs. 1-8), Sec. III.A for the "
                  "propagator (Eqs. 15-17, Fig. 3), Sec. III.B for the layer integrals "
                  "(Eq. 18), Sec. IV.A for the wall (Eq. 22) and Sec. IV.B for the force "
                  "drop in a finite cell (Eq. 28) and the periodic formula (Eq. 29)",
        substitute=False,
        notes="The copy read is the authors' arXiv version (cond-mat/0403647v1) of the EPJE "
              "article. The source derives the elastic response to one plastic event and "
              "runs no collective flow; its conclusion names coupling a local plastic law "
              "to this propagator as the next step. That step, the registry's mechanism, is "
              "built here with choices of its own: a periodic L x L lattice, uniform yield "
              "thresholds redrawn after each event, a fixed plastic strain per event, and "
              "lattice wave numbers 2 sin(k/2) in Eq. 16, which make the far field converge "
              "to Eq. 17 (the bare k form leaves a 14% error along the axes at any range). "
              "Reproduced: the quadrupolar cos(4 theta)/(pi r^2) field with stress raised "
              "along the shear axes and lowered on the diagonals; zero net stress on every "
              "layer beyond the uniform relaxation (Eq. 18); and the mean-stress drop "
              "2 mu eps0 a^2/(H L) of Eq. 28, the same wherever the event happens. The flow "
              "curve, flow stress and avalanches are this implementation's, with no source "
              "figure to compare. Not built: walls (Eq. 22 is a formula only), the "
              "displacement field and the 3D case.",
    ),
    analytic=("propagator_fourier", "propagator_real", "propagator_wall", "plate_force_drop",
              "mean_stress_drop"),
    verification=(
        _T + "test_propagator_is_quadrupolar_and_falls_as_inverse_square",
        _T + "test_no_net_stress_on_a_layer_beyond_the_uniform_relaxation",
        _T + "test_one_event_lowers_the_mean_stress_wherever_it_happens",
        _T + "test_shear_gives_a_flow_stress_with_triggered_avalanches",
    ),
)

ELASTOPLASTIC_SPECS = (ELASTOPLASTIC,)
