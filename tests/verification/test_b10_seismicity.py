"""PM-378, rate-and-state seismicity.

Checked against J. H. Dieterich, 'A constitutive law for rate of
earthquake production and its application to earthquake clustering',
Journal of Geophysical Research 99 (1994) 2601-2618.
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_seismicity import (
    seismicity_after_step,
    seismicity_after_step_fixed,
    seismicity_crack_stress,
    seismicity_duration_from_recurrence,
    seismicity_merge_time,
    seismicity_omori,
    seismicity_omori_coefficients,
    seismicity_rate,
    seismicity_rate_at_distance,
    seismicity_relaxation_time,
    seismicity_state_after_step,
    seismicity_state_constant_stress,
    seismicity_state_linear_stress,
    seismicity_state_log_stress,
    seismicity_steady_state,
    seismicity_zone_edge,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-378")

A, SIGMA, RATE, BACKGROUND, STEP = 0.01, 100.0, 0.1, 100.0, 3.0
PRODUCT = A * SIGMA                                   # A sigma = 1 MPa
DURATION = 10.0                                       # t_a = A sigma / tau dot, Eq. 14


def test_the_state_variable_settles_and_the_rate_follows_it() -> None:
    """Eqs. 10 and 11: left alone the state settles on 1 / tau dot and the rate is the
    background rate."""
    assert abs(seismicity_steady_state(RATE) - 1.0 / RATE) < 1e-12
    settled = seismicity_steady_state(RATE)
    assert abs(seismicity_rate(settled, BACKGROUND, RATE) - BACKGROUND) < 1e-9
    # at steady state the ratio of rates is the ratio of stressing rates
    faster = seismicity_steady_state(3.0 * RATE)
    assert abs(seismicity_rate(faster, BACKGROUND, RATE) / BACKGROUND - 3.0) < 1e-12
    assert abs(seismicity_relaxation_time(A, SIGMA, RATE) - DURATION) < 1e-12
    # Eq. B7, constant stress: the state climbs by t / A sigma and the rate decays as 1/t
    assert abs(seismicity_state_constant_stress(0.0, 5.0, A, SIGMA) - 5.0 / PRODUCT) < 1e-12
    # Eq. B17 relaxes back to the steady state from either side
    for start in (0.1, 1.0, 50.0):
        assert abs(seismicity_state_linear_stress(start, 1e4, A, SIGMA, RATE) - 1.0 / RATE) < 1e-6
        assert abs(seismicity_state_linear_stress(start, 0.0, A, SIGMA, RATE) - start) < 1e-12
    # Eq. B21, logarithmic stressing, agrees with Eq. B7 when the stressing vanishes
    assert abs(seismicity_state_log_stress(2.0, 3.0, A, SIGMA, 1e-12, 1.0)
               - seismicity_state_constant_stress(2.0, 3.0, A, SIGMA)) < 1e-6


def test_a_stress_step_multiplies_the_rate_by_the_exponential_of_the_step() -> None:
    """Eq. B11: the step divides the state by exp(delta tau / A sigma), so the rate jumps by
    that factor. This is the whole of the model's account of aftershocks."""
    settled = seismicity_steady_state(RATE)
    after = seismicity_state_after_step(settled, 50.0, STEP, SIGMA, A)
    assert abs(after - settled * np.exp(-STEP / PRODUCT)) < 1e-12
    run = simulate(M, None, {}, seed=1)
    assert abs(run.scalars["initial_rate_over_background"] - np.exp(STEP / PRODUCT)) < 1e-9
    assert abs(float(np.asarray(run.series["rate over background"])[0])
               - np.exp(STEP / PRODUCT)) < 1e-9
    assert abs(run.scalars["stress_step_over_product"] - 3.0) < 1e-12
    # a drop in effective normal stress does the same work as a rise in shear stress
    dropped = seismicity_state_after_step(settled, 50.0, 0.0, SIGMA, A, normal_step=-10.0,
                                          alpha=0.23)
    assert dropped < settled                           # the rate goes up
    raised = seismicity_state_after_step(settled, 50.0, 0.0, SIGMA, A, normal_step=10.0,
                                         alpha=0.23)
    assert raised > settled
    assert abs(seismicity_state_after_step(settled, 50.0, 0.0, SIGMA, A) - settled) < 1e-12


def test_the_run_follows_the_closed_form_of_the_decay() -> None:
    """Eq. 12: with the stressing going on, the rate decays from the step and merges back into
    the background rate."""
    run = simulate(M, None, {}, seed=1)
    time = np.asarray(run.t)
    ratio = np.asarray(run.series["rate over background"])
    closed = np.array([seismicity_after_step(float(t), BACKGROUND, STEP, A, SIGMA, RATE, RATE)
                       / BACKGROUND for t in time])
    assert float(np.abs(ratio - closed).max()) < 1e-10 * float(closed.max())
    assert abs(run.scalars["aftershock_duration"] - DURATION) < 1e-12
    # by a few durations it is back where it started, which is what makes t_a the duration
    assert abs(ratio[-1] - 1.0) < 1e-6
    at_duration = float(ratio[int(np.argmin(np.abs(time - DURATION)))])
    assert 1.0 < at_duration < 2.0
    assert float(ratio[int(np.argmin(np.abs(time - 5.0 * DURATION)))]) < 1.1
    assert ratio[0] > 20.0 and float(np.diff(ratio).max()) <= 0.0     # it only ever falls


def test_the_decay_is_omori_law_when_the_stressing_stops() -> None:
    """Eqs. 13 and 15-18: with the stress held fixed the decay is exactly R = a / (b + t), and
    b is the time t_e at which the rate joins the 1/t line."""
    run = simulate(M, None, {}, seed=1, variant="held_fixed")
    time = np.asarray(run.t)
    rate = np.asarray(run.series["earthquake rate"])
    first, second = seismicity_omori_coefficients(BACKGROUND, STEP, A, SIGMA, RATE)
    omori = np.array([seismicity_omori(float(t), first, second) for t in time])
    assert float(np.abs(rate - omori).max()) < 1e-9 * float(omori.max())
    closed = np.array([seismicity_after_step_fixed(float(t), BACKGROUND, STEP, A, SIGMA, RATE)
                       for t in time])
    assert float(np.abs(rate - closed).max()) < 1e-9 * float(closed.max())
    assert abs(run.scalars["omori_b"] - seismicity_merge_time(STEP, A, SIGMA, RATE)) < 1e-12
    assert abs(first - BACKGROUND * DURATION) < 1e-9          # Eq. 17, a = r t_a
    assert abs(second - DURATION * np.exp(-STEP / PRODUCT)) < 1e-9
    # past t_e the decay is a clean 1/t, which is Omori's law with p = 1
    window = (time > 20.0 * second) & (time < 200.0)
    slope = float(np.polyfit(np.log(time[window]), np.log(rate[window]), 1)[0])
    assert abs(slope + 1.0) < 0.02
    # and the run with the stressing going on leaves that line, which is why the source
    # prefers Eq. 12 for real sequences
    going = simulate(M, None, {}, seed=1)
    late = np.asarray(going.series["earthquake rate"])[-1]
    assert late > 10.0 * float(rate[-1])


def test_the_duration_is_the_recurrence_time_over_the_stress_drop() -> None:
    """Eq. 19: t_a = t_r A sigma / (-delta tau_e), the prediction the source tests against the
    ten earthquakes of its Table 2."""
    run = simulate(M, None, {}, seed=1)
    recurrence = 100.0                      # -delta tau_e / tau dot = 10 MPa / 0.1 MPa a year
    assert abs(seismicity_duration_from_recurrence(recurrence, A, SIGMA, -10.0)
               - run.scalars["aftershock_duration"]) < 1e-9
    # Fig. 3 draws three lines, for -delta tau_e / A sigma of 10, 20 and 40; a sequence after a
    # bigger stress drop is shorter for the same recurrence time
    durations = [seismicity_duration_from_recurrence(recurrence, A, SIGMA, -drop)
                 for drop in (10.0, 20.0, 40.0)]
    assert durations[0] > durations[1] > durations[2]
    assert abs(durations[0] / durations[1] - 2.0) < 1e-12
    # the lines of Fig. 3 are straight with slope one in log-log: duration scales with
    # recurrence time
    assert abs(seismicity_duration_from_recurrence(1000.0, A, SIGMA, -10.0)
               - 10.0 * durations[0]) < 1e-9
    # Table 2's Loma Prieta: a recurrence time of 84-100 years gives a duration of years, not
    # decades, for the stress drops the source draws
    for drop in (10.0, 20.0, 40.0):
        assert 2.0 < seismicity_duration_from_recurrence(92.0, A, SIGMA, -drop) < 10.0


def test_the_aftershock_zone_appears_to_spread() -> None:
    """Eqs. 20-22: the stress change falls off with distance, so the rate near the rupture
    decays first and the visible edge of the zone moves outwards."""
    # Eq. 20: the square-root singularity at the tip and the 1/x^3 falloff far away
    near = seismicity_crack_stress(-10.0, 5.0, 5.005)
    far = seismicity_crack_stress(-10.0, 5.0, 50.0)
    assert near > 40.0                               # tens of times A sigma at the tip
    assert abs(far / (10.0 * 0.5 * (5.0 / 50.0) ** 3) - 1.0) < 0.01
    run = simulate(M, None, {}, seed=1)
    distance = np.asarray(run.node["distance"])
    change = np.asarray(run.node["stress_change"])
    assert float(np.diff(change).max()) < 0.0        # it only falls with distance
    assert abs(distance[0] - 1.001) < 1e-9 and abs(distance[-1] - 2.0) < 1e-9
    # Eq. 21 at a fixed time: the rate falls off with distance too
    rates = np.asarray(run.node["rate_at_distance"])
    assert float(np.diff(rates).max()) <= 0.0
    assert float(rates[-1]) >= BACKGROUND
    # Eq. 22: the apparent edge of the zone moves outwards as time passes
    edges = [seismicity_zone_edge(t, DURATION, -10.0, A, SIGMA, 5.0) / 5.0
             for t in (0.01, 0.1, 1.0, 5.0)]
    assert all(edges[i] < edges[i + 1] for i in range(3))
    assert 1.1 < edges[0] < 1.3 and 1.4 < edges[2] < 1.6      # the x_e marks of Fig. 4
    assert np.isnan(seismicity_zone_edge(2.0 * DURATION, DURATION, -10.0, A, SIGMA, 5.0))


def test_a_wide_ring_decays_more_slowly_than_a_point() -> None:
    """Fig. 5: counted over a region where the stress change varies, the rate falls off as
    t^-0.8 rather than the t^-1 of a single point."""
    run = simulate(M, None, {}, seed=1)
    time = np.asarray(run.t)
    ring = np.asarray(run.series["rate from the ring"]) / BACKGROUND
    window = (time >= 1e-4) & (time <= 3.0) & (ring > 1.5)
    slope = float(np.polyfit(np.log(time[window]), np.log(ring[window]), 1)[0])
    assert -0.9 < slope < -0.7
    assert float(ring[1]) > 1e4                     # Fig. 5a reaches 10^4 at t / t_a = 10^-5
    assert abs(float(ring[-1]) - 1.0) < 1e-6        # and comes back to the background rate
    # a single point, where every source felt the same step, decays as a clean 1/t instead
    point = simulate(M, None, {}, seed=1, variant="held_fixed")
    at = np.asarray(point.t)
    rate = np.asarray(point.series["earthquake rate"])
    inner = (at >= 10.0) & (at <= 200.0)
    assert float(np.polyfit(np.log(at[inner]), np.log(rate[inner]), 1)[0]) < slope - 0.1
    # Eq. 21 is Eq. 12 with the stress of Eq. 20 put in
    direct = seismicity_after_step(0.5, BACKGROUND, seismicity_crack_stress(-10.0, 5.0, 6.0),
                                   A, SIGMA, RATE, RATE)
    assert abs(seismicity_rate_at_distance(0.5, 6.0, BACKGROUND, -10.0, 5.0, A, SIGMA, RATE,
                                           RATE) - direct) < 1e-12
