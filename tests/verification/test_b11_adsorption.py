"""PM-375, random sequential adsorption.

Checked against J. W. Evans, 'Random and cooperative sequential
adsorption', Rev. Mod. Phys. 65 (1993) 1281: 1D dimer filling (Sec.
III.A.1), nearest-neighbour exclusion in 1D and on the square lattice
(Sec. III.B.3), square-lattice dimers (Sec. III.A.2), and the M-mer and
car-parking results of Secs. III.C and V.A.2.
"""

from __future__ import annotations

import math

import numpy as np

from unde import simulate
from unde.analytic_adsorption import (
    flory_sticking,
    kmer_coverage,
    kmer_jamming_expansion,
    monomer_exclusion_coverage,
    renyi_constant,
    square_dimer_jamming,
    square_nn_exclusion_jamming,
)
from unde.engines.e10_adsorption import offsets
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-375")


def test_nearest_neighbour_exclusion_follows_the_dimer_mapping() -> None:
    """In 1D a monomer that blocks its neighbours is a dimer on the dual lattice, so the
    coverage is half of Flory's and jams at (1 - e^-2)/2 = 0.432332."""
    run = simulate(MODEL, None, {"sites": 400000}, seed=1)
    sim, pred = np.asarray(run.series["coverage"]), np.asarray(run.series["predicted coverage"])
    assert np.max(np.abs(sim - pred)) < 0.002
    assert math.isclose(monomer_exclusion_coverage(math.inf, 1), 0.432332, abs_tol=1e-6)
    assert abs(run.scalars["jammed_coverage"] - 0.432332) < 0.0015
    # no two occupied sites are neighbours in the jammed state
    occ = run.node["occupied_when_jammed"].astype(bool)
    assert not np.any(occ & np.roll(occ, 1))
    # and no empty site is left with both neighbours empty
    assert not np.any(~occ & ~np.roll(occ, 1) & ~np.roll(occ, -1))


def test_dimer_filling_jams_at_flory_and_nord() -> None:
    """1D dimers: theta = 1 - exp(2 e^-t - 2), jamming at 1 - e^-2 = 0.86466, with
    S(theta) = (1 - theta)[1 + ln(1 - theta)/2]; square dimers jam at 0.9068."""
    run = simulate(MODEL, None, {"sites": 400000}, seed=2, variant="dimers")
    theta = np.asarray(run.series["coverage"])
    assert np.max(np.abs(theta - np.asarray(run.series["predicted coverage"]))) < 0.003
    stick = np.asarray(run.series["sticking probability"])
    assert np.max(np.abs(stick - [flory_sticking(x) for x in theta])) < 0.003
    assert abs(run.scalars["jammed_coverage"] - (1 - math.exp(-2))) < 0.002
    jams = [simulate(MODEL, None, {"sites": 250000, "steps": 1}, seed=s,
                     variant="square_dimers").scalars["jammed_coverage"] for s in range(3)]
    assert abs(np.mean(jams) - square_dimer_jamming()) < 0.002, jams


def test_square_lattice_exclusion_jams_at_0_364() -> None:
    """Nearest-neighbour exclusion on the square lattice jams at 0.36413, in c(2 x 2)
    checkerboard domains of both sublattices."""
    assert len(offsets("square", 1.0)) == 4 and len(offsets("square", math.sqrt(2))) == 8
    runs = [simulate(MODEL, None, {"sites": 250000, "steps": 1}, seed=s,
                     variant="square_lattice") for s in range(3)]
    jam = np.mean([r.scalars["jammed_coverage"] for r in runs])
    assert abs(jam - square_nn_exclusion_jamming()) < 0.002, jam
    run = runs[0]
    side = run.scalars["width"]
    occ = run.node["occupied_when_jammed"].reshape(side, side).astype(bool)
    assert not np.any(occ & np.roll(occ, 1, 0)) and not np.any(occ & np.roll(occ, 1, 1))
    parity = np.add.outer(np.arange(side), np.arange(side)) % 2
    even = np.mean(occ[parity == 0])
    odd = np.mean(occ[parity == 1])
    # both sublattices are populated about equally, each locally near-perfectly
    assert abs(even - odd) < 0.02 and even < 0.5 and odd < 0.5


def test_longer_exclusion_approaches_car_parking() -> None:
    """A monomer that blocks R sites each side is an (R + 1)-mer: MacKenzie's 0.82365
    for R = 2, and (R + 1) theta_J tends to Renyi's 0.747598 as R grows, with the
    leading 0.216181 / M correction of Sec. V.A.2."""
    assert math.isclose(kmer_coverage(math.inf, 3), 0.82365, abs_tol=1e-5)
    assert math.isclose(renyi_constant(), 0.74759792, abs_tol=1e-7)
    for r in (2, 4, 9):
        run = simulate(MODEL, None, {"sites": 300000, "exclusion": r, "steps": 2,
                                     "max_time": 2.0}, seed=r)
        assert abs((r + 1) * run.scalars["jammed_coverage"]
                   - kmer_coverage(math.inf, r + 1)) < 0.004
    big = 400
    excess = kmer_coverage(math.inf, big) - renyi_constant()
    assert math.isclose(excess * big, 0.216181, abs_tol=2e-4)
    # the 1/M^2 term is 0.0362 from the exact formula; the review prints 0.362559
    m = 100
    second = (kmer_coverage(math.inf, m) - renyi_constant() - 0.216181 / m) * m * m
    assert math.isclose(second, 0.0362, abs_tol=5e-4)
    assert kmer_jamming_expansion(m) - kmer_coverage(math.inf, m) > 2e-5
