"""Specification of random sequential adsorption of batch B11 (PM-375,
engine E10).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, RandomAdsorptionRule, SourceRef
from ._b11 import p, wiring

_T = "tests/verification/test_b11_adsorption.py::"
_R = wiring("sites", "exclusion", "max_time", "steps")

ADSORPTION = ModelSpec(
    id="PM-375", name="Random sequential adsorption", engine="E10",
    summary="Particles land on a surface one at a time at random places and stick where they "
            "land. Each one keeps others from landing too close, so the surface never fills: "
            "it jams with gaps too small for anything to fit. The jammed coverage is not what "
            "a surface in equilibrium would reach, and it depends on the shape of the "
            "particles and the reach of their exclusion. The same picture describes atoms "
            "settling on a crystal face, proteins on a membrane, cars parking along a kerb "
            "and reactions along a polymer chain.",
    rule=RandomAdsorptionRule(**_R),
    variants={"square_lattice": RandomAdsorptionRule(**_R, lattice="square"),
              "dimers": RandomAdsorptionRule(**_R, particle="dimer"),
              "square_dimers": RandomAdsorptionRule(**_R, lattice="square", particle="dimer")},
    substrates=("none",),
    params=(
        p("sites", "N", "number of lattice sites (a square lattice uses the largest square "
          "that fits)", 100000.0, "a hundred thousand, enough to pin the jammed coverage to "
          "about 0.002", lower=9.0, upper=1e8),
        p("exclusion", "R", "exclusion radius of a monomer, in lattice spacings (0 = none)",
          1.0, "one, nearest-neighbour exclusion, the basic model of the source's Sec. "
          "III.B.3", origin="source", upper=1000.0),
        p("max_time", "t_max", "time of the last step, in units of one attempt per site", 6.0,
          "six, by which the coverage of nearest-neighbour exclusion is within 0.2% of "
          "jamming", lower=1e-6, upper=1e6),
        p("steps", "steps", "number of evenly spaced times recorded", 60.0,
          "sixty, a step of 0.1", lower=1.0, upper=1e6),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/revmodphys.65.1281",
        implemented_from="J. W. Evans, 'Random and cooperative sequential adsorption', Rev. "
                         "Mod. Phys. 65 (1993) 1281-1329",
        url="https://doi.org/10.1103/revmodphys.65.1281",
        read="full",
        locations="Sec. III.A for random dimer filling (Eq. 3, Flory's 1 - e^-2 and the "
                  "sticking probability, the square lattice's 0.9068), Sec. III.B.3 for RSA "
                  "with nearest-neighbour exclusion (the mapping to dimers in 1D, 0.432332, "
                  "and the square lattice's 0.36413), Sec. III.C for car parking and Renyi's "
                  "0.74759792, Sec. V.A.2 for M-mers (MacKenzie's 0.82365 for trimers and the "
                  "large-M expansion)",
        substitute=False,
        notes="The copy read is the Iowa State University repository scan of the published "
              "review. Reproduced: the 1D kinetics and jamming of dimer filling and of "
              "nearest-neighbour exclusion, with Flory's sticking probability; the square "
              "lattice values 0.36413 and 0.9068; the checkerboard domains of "
              "nearest-neighbour exclusion; and the approach of a monomer excluding R sites "
              "each side, an (R + 1)-mer of the dual lattice, to Renyi's car parking constant, "
              "with MacKenzie's trimer value. Gap: the review prints the 1/M^2 coefficient of "
              "the large-M expansion as 0.362559; the exact M-mer formula gives 0.0362, so "
              "the printed value seems to have lost a zero. Not built: cooperative filling "
              "(Sec. III.B.1-2, V.B), continuum parking in 2D, competitive and multilayer "
              "adsorption, and the percolation of the jammed state (Sec. VI).",
    ),
    analytic=("flory_dimer_coverage", "flory_sticking", "kmer_coverage",
              "monomer_exclusion_coverage", "renyi_constant", "kmer_jamming_expansion",
              "square_nn_exclusion_jamming", "square_dimer_jamming"),
    verification=(
        _T + "test_nearest_neighbour_exclusion_follows_the_dimer_mapping",
        _T + "test_dimer_filling_jams_at_flory_and_nord",
        _T + "test_square_lattice_exclusion_jams_at_0_364",
        _T + "test_longer_exclusion_approaches_car_parking",
    ),
)

ADSORPTION_SPECS = (ADSORPTION,)
