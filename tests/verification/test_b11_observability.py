"""PM-549, network observability transitions.

Checked against Y. Yang, J. Wang and A. E. Motter, 'Network
observability transitions', arXiv:1301.5916 (Phys. Rev. Lett. 109
(2012) 258701) and its supplement: the LOC size of Eq. 3, the threshold
of Eq. 4, the dependence of phi_c on <k> and sigma^2 of Fig. 2b, and the
bounds phi_b and phi_B of the supplement.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from unde import simulate
from unde.analytic_observability import (
    gamma_degrees,
    observability_bounds,
    observability_loc,
    observability_moments,
    observability_threshold,
    poisson_degrees,
    power_law_degrees,
)
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-549")


def test_the_loc_size_follows_eq_3() -> None:
    """Simulated LOC sizes on configuration-model networks lie on Eq. 3."""
    for variant in (None, "poisson_degrees"):
        run = simulate(MODEL, None, variant=variant, seed=1)
        phi = np.asarray(run.t)
        size = np.asarray(run.series["LOC size"])
        predicted = np.asarray(run.series["predicted LOC size"])
        assert run.stop_reason == "absorbed" and abs(phi[-1] - 0.3) < 1e-12
        above = phi > run.scalars["predicted_threshold"] + 0.02
        assert above.sum() > 100
        assert np.max(np.abs(size[above] - predicted[above])) < 0.01, variant
        below = phi < 0.6 * run.scalars["predicted_threshold"]
        assert np.all(size[below] < 0.005)
        # observability spreads far faster than the PMUs themselves
        assert run.scalars["observable_fraction"] > 2.0 * run.scalars["phi"]
    # Eq. 3 is zero below the threshold and grows continuously above it
    pk = gamma_degrees(2.6, 2.0)
    phi_c = observability_threshold(pk)
    assert observability_loc(pk, 0.9 * phi_c) < 1e-6
    assert 0.0 < observability_loc(pk, 1.1 * phi_c) < 0.05
    # with a PMU everywhere the LOC is the giant component, 1 - G0(u) with u = G1(u)
    k = np.arange(pk.size)
    q = k[1:] * pk[1:] / (k @ pk)
    u = 0.0
    for _ in range(5000):
        u = float(np.polynomial.polynomial.polyval(u, q))
    giant = 1.0 - float(np.polynomial.polynomial.polyval(u, pk))
    assert abs(observability_loc(pk, 1.0) - giant) < 1e-9


def test_the_threshold_of_eq_4_matches_the_simulated_transition() -> None:
    """The peak of the second-largest observable component sits at Eq. 4's phi_c, with
    the small upward shift of a finite network."""
    for variant in (None, "poisson_degrees"):
        peaks, predicted = [], 0.0
        for seed in range(6):
            run = simulate(MODEL, None, {"max_fraction": 0.1, "steps": 100}, variant=variant,
                           seed=seed)
            peaks.append(run.scalars["measured_threshold"])
            predicted = run.scalars["predicted_threshold"]
        shift = float(np.median(peaks)) - predicted
        assert 0.0 <= shift < 0.008, (variant, peaks, predicted)
    # phi_c is far below one for power-grid-like networks (the inset of Fig. 2a)
    assert observability_threshold(gamma_degrees(2.6, 2.0)) < 0.05
    assert observability_threshold(poisson_degrees(2.6)) < 0.05


def test_the_threshold_falls_with_mean_degree_and_variance() -> None:
    """Fig. 2b: the transition occurs earlier in denser and more heterogeneous networks."""
    for variance in (1.0, 2.0, 3.0, 4.0):
        by_mean = [observability_threshold(gamma_degrees(mean, variance))
                   for mean in (2.0, 2.5, 3.0, 3.5, 4.0)]
        assert all(b < a for a, b in pairwise(by_mean)), (variance, by_mean)
    for mean in (2.0, 3.0, 4.0):
        by_variance = [observability_threshold(gamma_degrees(mean, variance))
                       for variance in (1.0, 2.0, 3.0, 4.0)]
        assert all(b < a for a, b in pairwise(by_variance)), (mean, by_variance)
    # the region of Fig. 2b, <k> between 2.5 and 4 and sigma^2 between 2 and 4, has
    # thresholds of a few hundredths, like the isolines drawn there
    for mean, variance in ((2.5, 2.0), (3.0, 3.0), (4.0, 4.0)):
        assert 0.005 < observability_threshold(gamma_degrees(mean, variance)) < 0.06
    # a heavy-tailed degree distribution with alpha <= 3: phi_c goes to zero with the cut-off
    cut = [observability_threshold(power_law_degrees(2.5, 2, kmax)) for kmax in (30, 300, 3000)]
    assert all(b < a for a, b in pairwise(cut)) and cut[-1] < 0.003


def test_the_supplement_bounds_hold_and_scale() -> None:
    """phi_b <= phi_c <= phi_B; phi_B depends only on c, vanishes as c grows and obeys
    |1 - phi_B| ~ |1 - c|^(1/3) near c = 1."""
    for pk in (gamma_degrees(2.6, 2.0), gamma_degrees(3.5, 1.5), gamma_degrees(2.2, 4.0),
               poisson_degrees(2.0), poisson_degrees(4.0)):
        m = observability_moments(pk)
        lower, upper = observability_bounds(m["c"], m["k3_over_k"])
        phi_c = observability_threshold(pk)
        assert lower - 1e-6 <= phi_c <= upper + 1e-6, (m, lower, phi_c, upper)
    uppers = [observability_bounds(c)[1] for c in (1.5, 2.0, 4.0, 8.0, 16.0)]
    assert all(b < a for a, b in pairwise(uppers)) and uppers[-1] < 0.005
    gaps = np.array([1.0 - observability_bounds(1.0 + eps)[1] for eps in (1e-3, 1e-4, 1e-5)])
    slopes = np.diff(np.log(gaps)) / np.diff(np.log([1e-3, 1e-4, 1e-5]))
    assert np.all(np.abs(slopes - 1.0 / 3.0) < 0.02)
