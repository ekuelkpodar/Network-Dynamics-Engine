"""PM-351, elastoplastic model.

Checked against G. Picard, A. Ajdari, F. Lequeux and L. Bocquet, 'Elastic
consequences of a single plastic event', Eur. Phys. J. E 15 (2004) 371:
the quadrupolar propagator (Eqs. 16-17), the layer integral of Eq. 18,
the force drop of Eq. 28, and the registry's mechanism of yielding sites
that redistribute stress with both signs and trigger further yielding.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad

from unde import simulate
from unde.analytic_elastoplastic import (
    mean_stress_drop,
    plate_force_drop,
    propagator_fourier,
    propagator_real,
    propagator_wall,
)
from unde.engines.e7_elastoplastic import lattice_propagator, real_kernel
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-351")


def test_propagator_is_quadrupolar_and_falls_as_inverse_square() -> None:
    """The lattice propagator's far field is cos(4 theta)/(pi r^2) (Eq. 17): positive along
    the shear axes, negative on the diagonals, falling as 1/r^2; Eq. 16 is its Fourier
    transform, and a wall doubles it (Eq. 22)."""
    g = real_kernel(lattice_propagator(512))
    for x, y in ((16, 0), (0, 16), (16, 16), (16, 8), (8, 24), (24, 0)):
        exact = float(propagator_real(x, y))
        assert abs(g[y, x] - exact) < 0.03 * abs(exact) + 1e-5
    assert g[0, 16] > 0 and g[16, 0] > 0 and g[16, 16] < 0
    assert abs(g[0, 8] / g[0, 16] - 4.0) < 0.2
    # Eq. 16: the continuum transform equals the lattice one at small q
    assert abs(float(propagator_fourier(0.01, 0.01)) + 1.0) < 1e-12
    assert float(propagator_fourier(0.0, 0.3)) == 0.0
    small = lattice_propagator(512)[3, 5]
    assert abs(small - float(propagator_fourier(2 * math.pi * 5 / 512, 2 * math.pi * 3 / 512))) < 1e-3
    assert float(propagator_wall(3.0, 4.0)) == 2.0 * float(propagator_real(3.0, 4.0))
    run = simulate(MODEL, None, {}, seed=1)
    s = run.scalars
    assert s["self_kick"] < 0 < s["axis_neighbour_kick"] and s["diagonal_neighbour_kick"] < 0
    assert 0.3 < s["share_of_kicks_positive"] < 0.5


def test_no_net_stress_on_a_layer_beyond_the_uniform_relaxation() -> None:
    """Eq. 18: the shear stress an event adds integrates to zero along any layer of an
    infinite medium; in the periodic L x L box each layer, the event's own included, keeps
    only the uniform relaxation delta F = -2 mu eps0 a^2 / H of Eq. 28 with H = L."""
    for y in (0.5, 2.0, 7.0):
        lhs = quad(lambda x, yy=y: float(propagator_real(x, yy)), -np.inf, 0, limit=400)[0]
        rhs = quad(lambda x, yy=y: float(propagator_real(x, yy)), 0, np.inf, limit=400)[0]
        assert abs(lhs + rhs) < 1e-6
    params = {"size": 48.0, "shear_modulus": 2.0, "plastic_strain": 0.3}
    run = simulate(MODEL, None, params, seed=1, variant=None)
    sums = np.array(run.scalars["layer_sums"])
    assert sums.shape == (48,)
    assert np.allclose(sums, plate_force_drop(2.0, 0.3, 1.0, 48.0), atol=1e-12)


def test_one_event_lowers_the_mean_stress_wherever_it_happens() -> None:
    """Eq. 28: one event at any position relaxes the mean stress by 2 mu eps0 a^2/(H L),
    scaling as one over the system size."""
    for size in (16, 32, 64):
        g = lattice_propagator(size)
        for site in ((0, 0), (3, 11), (size - 1, size // 2)):
            field = np.zeros((size, size))
            field[site] = 1.0
            change = 2.0 * 1.0 * 0.5 * np.real(np.fft.ifft2(g * np.fft.fft2(field)))
            assert abs(change.mean() - mean_stress_drop(1.0, 0.5, 1.0, size, size)) < 1e-14
    run = simulate(MODEL, None, {}, seed=2)
    assert abs(run.scalars["mean_stress_drop_per_event"] - 1.0 / 4096) < 1e-15


def test_shear_gives_a_flow_stress_with_triggered_avalanches() -> None:
    """Under shear the mean stress rises elastically (slope mu) and settles at a flow stress
    below the mean threshold; stress pushed onto other sites makes most events triggered
    ones and avalanches of hundreds of sites, while spreading the same release evenly
    (every other site unloaded) triggers none."""
    run = simulate(MODEL, None, {}, seed=3)
    stress = np.array(run.series["mean shear stress"])
    strain = np.array(run.series["shear strain"])
    early = strain < 0.4
    assert np.allclose(stress[early], strain[early], atol=1e-9)
    s = run.scalars
    assert 0.6 < s["flow_stress"] < 0.85 and s["flow_stress_spread"] < 0.03
    assert s["triggered_share"] > 0.7 and s["largest_avalanche"] > 100
    # steady state: plastic strain grows at the rate that balances the loading
    plastic = np.array(run.series["plastic strain"])
    rate = (plastic[-1] - plastic[len(plastic) // 2]) / (strain[-1] - strain[len(strain) // 2])
    assert abs(rate - 0.5) < 0.05
    mean_field = simulate(MODEL, None, {}, seed=3, variant="uniform_redistribution")
    m = mean_field.scalars
    assert m["share_of_kicks_positive"] == 0.0 and m["triggered_share"] == 0.0
    assert m["largest_avalanche"] < 20
