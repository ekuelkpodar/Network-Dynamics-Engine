"""PM-577, the radiation model of mobility.

Checked against F. Simini, M. C. Gonzalez, A. Maritan and A.-L.
Barabasi, 'A universal model for mobility and migration patterns',
arXiv:1111.0586 (Nature 484 (2012) 96-100): the flux of Eq. 2, its
independence of p(z) and of the job density, its r^-4 limit for a
uniform density, and its saturation where the gravity law of Eq. 1
diverges.
"""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np

from unde import simulate
from unde.analytic_radiation import (
    gravity_flux,
    radiation_flux,
    radiation_probability,
    radiation_saturation,
    radiation_stay_probability,
    radiation_uniform_exponent,
)
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-577")


def test_the_fluxes_follow_eq_2() -> None:
    """The literal job search reproduces T_ij = T_i m n / ((m + s)(m + n + s))."""
    assert abs(radiation_probability(10.0, 20.0, 30.0) - 200.0 / (40.0 * 60.0)) < 1e-15
    assert radiation_flux(10.0, 20.0, 30.0, 120.0) == 120.0 * radiation_probability(10, 20, 30)
    # summed over the destinations in order, Eq. 2 telescopes to 1 - m / M
    pops = [7.0, 3.0, 11.0, 2.0, 5.0]
    m, s, total = 4.0, 0.0, 0.0
    for n in pops:
        total += radiation_probability(m, n, s)
        s += n
    assert abs(total - (1.0 - radiation_stay_probability(m, m + sum(pops)))) < 1e-12
    run = simulate(MODEL, None, seed=1)
    sc = run.scalars
    assert run.stop_reason == "absorbed" and sc["origins_done"] == 225
    assert sc["pairs_compared"] > 1000
    # multinomial counts are a little less noisy than Poisson ones, so slightly under one
    assert 0.6 < sc["chi2_per_pair"] < 1.2
    assert abs(sc["stayed_home"] - sc["predicted_stayed_home"]) < 4.0 * math.sqrt(
        sc["predicted_stayed_home"])
    assert abs(sc["mean_trip_distance"] / sc["predicted_mean_trip_distance"] - 1.0) < 0.02
    assert sc["flux_never_exceeds_origin"]
    # the simulated and predicted fluxes agree pair by pair in the event list
    sim, pred = np.asarray(run.events["commuters"]), np.asarray(run.events["predicted"])
    big = pred > 200.0
    assert big.sum() > 20
    assert np.all(np.abs(sim[big] - pred[big]) < 5.0 * np.sqrt(pred[big]))


def test_the_fluxes_do_not_depend_on_the_benefits_or_the_job_density() -> None:
    """Eq. 2 is independent of p(z) and of n_jobs."""
    uniform = simulate(MODEL, None, seed=4).scalars
    exponential = simulate(MODEL, None, variant="exponential_benefits", seed=5).scalars
    for sc in (uniform, exponential):
        assert 0.6 < sc["chi2_per_pair"] < 1.2
        assert abs(sc["mean_trip_distance"] / sc["predicted_mean_trip_distance"] - 1.0) < 0.03
    # with the same random numbers the two benefit laws give identical choices: only ranks matter
    a = simulate(MODEL, None, seed=6).scalars
    b = simulate(MODEL, None, variant="exponential_benefits", seed=6).scalars
    assert a["mean_trip_distance"] == b["mean_trip_distance"]
    assert a["stayed_home"] == b["stayed_home"]
    # one job per resident or one per hundred: the same flux law
    for density in (1.0, 100.0):
        sc = simulate(MODEL, None, {"job_density": density}, seed=7).scalars
        assert 0.6 < sc["chi2_per_pair"] < 1.2, density
        assert abs(sc["mean_trip_distance"] / sc["predicted_mean_trip_distance"] - 1.0) < 0.03


def test_a_uniform_density_gives_a_gravity_law_in_r_to_the_minus_four() -> None:
    """s ~ r^2 turns Eq. 2 into f(r) = r^4 at large distance."""
    assert radiation_uniform_exponent() == -4.0
    exponents = []
    for locations in (225, 1681):
        run = simulate(MODEL, None, {"locations": locations, "commuting": 0.01},
                       variant="uniform_density", seed=1)
        exponents.append(run.scalars["distance_exponent"])
        assert 0.5 < run.scalars["chi2_per_pair"] < 1.2
    assert abs(exponents[-1] + 4.0) < 0.05
    assert abs(exponents[-1] + 4.0) < abs(exponents[0] + 4.0)


def test_the_flux_saturates_where_the_gravity_law_diverges() -> None:
    """Point (v): T_ij tends to T_i m / (m + s) as n grows; Eq. 1 grows without bound."""
    m, s, total = 1000.0, 5000.0, 100.0
    limit = radiation_saturation(m, s, total)
    assert abs(limit - total * m / (m + s)) < 1e-12
    fluxes = [radiation_flux(m, n, s, total) for n in (1e3, 1e5, 1e7, 1e9)]
    assert all(b > a for a, b in pairwise(fluxes))
    assert all(f < limit <= total for f in fluxes)
    assert abs(fluxes[-1] - limit) < 1e-5 * limit
    gravity = [gravity_flux(m, n, 50.0) for n in (1e3, 1e5, 1e7, 1e9)]
    assert gravity[-1] > total and gravity[-1] / gravity[0] == 1e6
