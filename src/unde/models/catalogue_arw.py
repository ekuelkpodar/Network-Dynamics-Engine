"""Specification of activated random walks of batch B15 (PM-508, engine E9).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ActivatedRandomWalkRule, ModelSpec, SourceRef
from ._b15 import p, wiring

_T = "tests/verification/test_b15_arw.py::"
_R = wiring("sleep", "density", "bias")

ARW = ModelSpec(
    id="PM-508", name="Activated random walk", engine="E9",
    summary="Particles wander along a line of sites. Each one can doze off, but only when it "
            "is alone on its site; a sleeping particle stays put until another one lands on "
            "it and wakes it. Sparse systems fall asleep for good, crowded ones keep "
            "waking each other up forever. Between them lies a critical density, at least "
            "lambda/(1 + lambda) for falling-asleep rate lambda, which is where systems "
            "that are fed particles and drained at their edges settle by themselves.",
    rule=ActivatedRandomWalkRule(**_R),
    variants={"open_segment": ActivatedRandomWalkRule(**_R, boundary="open")},
    substrates=("static",),
    params=(
        p("sleep", "lambda", "halting rate: rate at which an active particle falls asleep "
          "(effective only when alone on its site)", 1.0,
          "one, which puts the lower bound lambda/(1 + lambda) of Theorem 2 at 1/2",
          lower=1e-6, upper=1e6),
        p("density", "mu", "mean particles per site (i.i.d. Poisson at the start)", 0.3,
          "0.3, below the lower bound of the critical density for lambda = 1, so the system "
          "fixates", lower=0.0, upper=100.0),
        p("bias", "p", "probability that a jump goes to the right neighbour", 0.5,
          "one half, the nearest-neighbour symmetric walk of Theorem 2 (1: the totally "
          "asymmetric case, where the critical density is exactly lambda/(1 + lambda))", origin="source",
          lower=0.0, upper=1.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1007/s00222-011-0344-5",
        implemented_from="L. T. Rolla and V. Sidoravicius, 'Absorbing-state phase transition "
                         "for driven-dissipative stochastic dynamics on Z', Invent. Math. 188 "
                         "(2012) 127-150 (arXiv:0908.1152v7, same numbering as the article)",
        url="https://arxiv.org/abs/0908.1152",
        read="sections",
        locations="Section 1 (the models, driven-dissipative finite volume), Section 2 (the "
                  "ARW rates and Theorem 2), Section 3 (Diaconis-Fulton representation, "
                  "abelian property)",
        substitute=False,
        notes="Built from the arXiv preprint (Ekue approved preprint builds for batch B15). "
              "The preprint states that it has the same numbering as the published article. "
              "The stochastic sandpile (Theorem 1) and the proofs of Sections 4-6 are not "
              "implemented. Infinite-volume fixation is checked on finite rings "
              "(REGISTRY_ISSUES 40.B).",
    ),
    verification=(
        _T + "test_low_density_fixates",
        _T + "test_density_above_one_never_fixates",
        _T + "test_totally_asymmetric_threshold_is_lambda_over_one_plus_lambda",
        _T + "test_abelian_property_of_the_diaconis_fulton_representation",
        _T + "test_open_segment_loses_mass_until_stable",
        _T + "test_sleeping_only_when_alone",
    ),
)

ARW_SPECS = (ARW,)
