"""Verification of the fire-diffuse-fire model (PM-241) against Ponce Dawson,
Keizer, Pearson, 'Fire-diffuse-fire model of dynamics of intracellular calcium
waves', Proc. Natl. Acad. Sci. USA 96, 6060 (1999).  Equation and figure
numbers are that paper's.

In the source's units lengths are in site spacings d, times in d^2 / D and the
level is u = (c - c_b) / (c_T - c_b); Gamma = (sigma / d^3) / (c_T - c_b) and
beta = D tau / d^2 (Eqs. 1-2).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from scipy.integrate import quad

from unde import analytic, simulate
from unde.engines.e4_transients import fdf_level

# Fig. 2a as the text describes it (Gamma = 3.05, beta = 0.08) and the caption of Fig. 2b
D_A, SPACING_A = 25.0, 3.9
D_B, SPACING_B, TAU_B = 50.0, 3.0, 9.0
FIG_2B = {"spacing": SPACING_B, "diffusion": D_B, "open_time": TAU_B, "release": 1.35e-14,
          "threshold": 0.4, "basal": 0.3}


def _scaled(gamma: float, beta: float, spacing: float = 2.0, diffusion: float = 10.0) -> dict[str, Any]:
    """Parameters that give the two ratios, with threshold 1 and basal 0 so that
    concentrations are levels."""
    return {"spacing": spacing, "diffusion": diffusion, "open_time": beta * spacing ** 2 / diffusion,
            "threshold": 1.0, "basal": 0.0, "release": gamma * spacing ** 3 / 1e15}


def _heat(x: float, r: float) -> float:
    return math.exp(-x * x / (4.0 * r)) / math.sqrt(4.0 * math.pi * r)


def _level_by_quadrature(j: int, t: float, fired: np.ndarray, gamma: float, beta: float) -> float:
    """u at site j at time t from Eq. 9 with Green's function of the diffusion
    equation: every site i that fired at t_i < t contributes
    (Gamma / beta) int G(j - i, t - t') dt' over its release, done numerically."""
    total = 0.0
    for i in np.flatnonzero(fired < t):
        since = t - fired[i]
        total += quad(_heat_of_time, max(since - beta, 0.0), since, args=(float(j - i),),
                      epsabs=1e-13, epsrel=1e-12, limit=200)[0]
    return gamma / beta * total


def _heat_of_time(r: float, x: float) -> float:
    return _heat(x, r) if r > 0 else 0.0


def test_firing_times_solve_the_integral_form_of_eq_9() -> None:
    """Every site fires exactly when the concentration at it, computed from
    Eq. 9 by numerical quadrature of the diffusion kernel (not by the engine's
    closed form), reaches the threshold, and not before."""
    gamma, beta, unit = 3.2, 0.3, 2.0 ** 2 / 10.0
    run = simulate("PM-241", **_scaled(gamma, beta), sites=12, initial_sites=4, max_time=6.0 * unit)
    fired = run.events["firing_time"] / unit
    assert np.all(np.isfinite(fired)) and np.all(fired[:4] == 0.0)
    assert np.all(np.diff(fired[3:]) > 0)
    for j in range(4, 12):
        assert _level_by_quadrature(j, fired[j], fired, gamma, beta) == pytest.approx(1.0, abs=1e-9)
        earlier = np.linspace(fired[j - 1], fired[j], 42)[1:-1]
        assert max(_level_by_quadrature(j, t, fired, gamma, beta) for t in earlier) < 1.0
    # the recorded concentration at the end is the same field
    end = 6.0
    for j in (0, 5, 11):
        assert run.events["concentration"][j] == pytest.approx(
            _level_by_quadrature(j, end, fired, gamma, beta), abs=1e-9)


def test_released_calcium_is_conserved() -> None:
    """Eq. 9 has no sink: once the sites have closed, the calcium above the basal
    level, integrated along the line, is sigma / d^2 per site that fired (the
    concentration is an average over the cross-section d^2 of a site).  Far
    behind the front the concentration is sigma / d^3 + c_b (the text after
    Eq. 2: 0.66 uM for Gamma = 3.05 with the thresholds of Fig. 2a)."""
    gamma, beta = 3.05, 0.08
    release = gamma * 0.2 * SPACING_A ** 3 / 1e15
    run = simulate("PM-241", release=release, open_time=beta * SPACING_A ** 2 / D_A, sites=80,
                   max_time=18.0)
    assert run.scalars["propagated"] == 1.0 and run.series["sites_open"][-1] == 0.0
    unit = SPACING_A ** 2 / D_A
    fired = run.events["firing_time"] / unit
    x = np.linspace(-120.0, 200.0, 64001)  # in site spacings; the field is below 1e-30 at the ends
    level = fdf_level(x, 18.0 / unit, fired, gamma, beta)
    assert level[0] < 1e-30 and level[-1] < 1e-30
    amount = float(np.sum(0.5 * (level[1:] + level[:-1]) * np.diff(x)))  # trapezoid, in units of d (c_T - c_b)
    assert amount == pytest.approx(80 * gamma, rel=1e-9)
    # inside the array, long after the front has passed: the plateau.  The array is finite and
    # calcium spreads past its ends, so the value lies slightly below (measured: by 6e-5 of it)
    plateau = run.events["concentration"][30]
    full = 0.05 + release / SPACING_A ** 3 * 1e15
    assert 0.0 < full - plateau < 2e-4 * full
    assert round(plateau, 2) == 0.66


def _finite_differences(gamma: float, beta: float, n: int, first: int, m: int, t_end: float) -> np.ndarray:
    """Eq. 9 on a grid of m cells per site spacing, explicit Euler in time; a
    site is one cell that receives Gamma / beta per unit time while open, and
    fires in the step in which its cell reaches 1 (time interpolated linearly)."""
    dx, pad = 1.0 / m, 12
    dt = 0.2 * dx * dx
    u = np.zeros((n - 1 + 2 * pad) * m + 1)
    site = (pad + np.arange(n)) * m
    fired = np.full(n, np.inf)
    fired[:first] = 0.0
    t = 0.0
    for _ in range(int(t_end / dt)):
        new = u.copy()
        new[1:-1] += 0.2 * (u[2:] - 2.0 * u[1:-1] + u[:-2])
        is_open = (fired <= t) & (t < fired + beta)
        new[site[is_open]] += dt * gamma / beta / dx
        t += dt
        for j in np.flatnonzero(np.isinf(fired) & (new[site] >= 1.0)):
            fired[j] = t - dt * (new[site[j]] - 1.0) / (new[site[j]] - u[site[j]])
        u = new
    return fired


def test_agrees_with_a_finite_difference_solution_of_eq_9() -> None:
    """A direct solution of the partial differential equation on a grid, with
    the firing rule applied to the grid values, approaches the engine's firing
    times as the grid is refined.  Measured largest differences: 0.0066 for 10
    cells per spacing and 0.0019 for 20 (in units of d^2 / D; the intervals
    between firings are about 0.42)."""
    gamma, beta, unit = 4.0, 0.5, 2.0 ** 2 / 10.0
    run = simulate("PM-241", **_scaled(gamma, beta), sites=9, initial_sites=3, max_time=4.0 * unit)
    fired = run.events["firing_time"] / unit
    assert np.all(np.isfinite(fired))
    coarse = float(np.max(np.abs(_finite_differences(gamma, beta, 9, 3, 10, 4.0) - fired)))
    fine = float(np.max(np.abs(_finite_differences(gamma, beta, 9, 3, 20, 4.0) - fired)))
    assert fine < coarse / 2.5  # the scheme is of second order in the cell size
    assert fine < 0.003


def _saltatory_condition(eta: float) -> float:
    """1 / Gamma for a steady wave with instantaneous release: site j fires a
    time k / eta after site j - k, and then sum_k G(k, k / eta) = 1 / Gamma."""
    k = np.arange(1.0, 400.0)
    return float(np.sum(np.sqrt(eta / (4.0 * math.pi * k)) * np.exp(-k * eta / 4.0)))


@pytest.mark.parametrize("gamma", [2.5, 3.05, 8.0])
def test_wave_settles_on_the_steady_wave_condition(gamma: float) -> None:
    """With instantaneous release (the source's extreme saltatory limit, Eq. 7)
    the interval between firings settles on the value at which the level at the
    next site, written as a sum of heat kernels, equals the threshold; with a
    finite release time it settles on the same condition with each kernel
    integrated over the release (done here by quadrature)."""
    unit = 2.0 ** 2 / 10.0
    run = simulate("PM-241", **_scaled(gamma, 0.0), sites=60, initial_sites=10, max_time=40.0 * unit)
    assert run.scalars["propagated"] == 1.0
    interval = float(np.diff(run.events["firing_time"][-2:])[0]) / unit
    assert _saltatory_condition(1.0 / interval) == pytest.approx(1.0 / gamma, rel=1e-9)
    assert analytic.fdf_wave_speed(gamma, 0.0) == pytest.approx(1.0 / interval, rel=1e-9)
    assert run.scalars["wave_speed"] == pytest.approx(2.0 / (interval * unit), rel=1e-9)

    beta = 0.7
    run = simulate("PM-241", **_scaled(gamma, beta), sites=60, initial_sites=10, max_time=60.0 * unit)
    assert run.scalars["propagated"] == 1.0
    interval = float(np.diff(run.events["firing_time"][-2:])[0]) / unit
    total = 0.0
    for k in range(1, 200):
        since = k * interval
        total += quad(_heat_of_time, max(since - beta, 0.0), since, args=(float(k),),
                      epsabs=1e-14, epsrel=1e-12, limit=200)[0] / beta
    assert total == pytest.approx(1.0 / gamma, rel=1e-8)
    assert analytic.fdf_wave_speed(gamma, beta) == pytest.approx(1.0 / interval, rel=1e-8)


def test_wave_speeds_of_figure_2() -> None:
    """The two wave speeds the source prints.

    Fig. 2a: 'A traveling saltatory wave solution (beta = 0.08 and Gamma = 3.05)
    ... with a velocity of 20 um/s' (D = 25 um^2/s, d = 3.9 um).
    Fig. 2b: caption values, Gamma = 5 and beta = 50, 'a velocity of 5.2 um/s';
    for it Luther's formula sqrt(Gamma D / tau) 'is accurate to within a few
    percent'.  The engine gives 20.10 and 5.206 um/s."""
    release = 3.05 * 0.2 * SPACING_A ** 3 / 1e15
    a = simulate("PM-241", release=release, open_time=0.08 * SPACING_A ** 2 / D_A, max_time=8.0)
    assert a.scalars["propagated"] == 1.0
    assert round(a.scalars["wave_speed"]) == 20
    assert a.scalars["wave_speed"] == pytest.approx(analytic.fdf_wave_speed(3.05, 0.08) * D_A / SPACING_A,
                                                    rel=1e-7)

    assert analytic.fdf_release_ratio(1.35e-14, 3.0, 0.4, 0.3) == pytest.approx(5.0, rel=1e-12)
    assert analytic.fdf_time_ratio(D_B, TAU_B, SPACING_B) == pytest.approx(50.0, rel=1e-12)
    b = simulate("PM-241", **FIG_2B, sites=150, initial_sites=8, scan_step=0.02, max_time=600.0)
    assert b.scalars["propagated"] == 1.0
    assert round(b.scalars["wave_speed"], 1) == 5.2
    luther = analytic.fdf_luther_speed(5.0, D_B, TAU_B)
    assert abs(luther / b.scalars["wave_speed"] - 1.0) < 0.03  # measured: 1.2%
    # 'For the continuous-fertilization wave ... this approximation is accurate ... It is,
    # however, completely incorrect for saltatory waves': for Fig. 2a it gives 39 um/s
    assert analytic.fdf_luther_speed(3.05, D_A, 0.08 * SPACING_A ** 2 / D_A) > 1.9 * a.scalars["wave_speed"]


def test_saltatory_and_continuous_waves() -> None:
    """'Only one site fires at a time' in the wave of Fig. 2a; in that of Fig. 2b
    'many sites are firing simultaneously', their number being 1 + v tau / d
    (16.6 for the printed speed)."""
    release = 3.05 * 0.2 * SPACING_A ** 3 / 1e15
    a = simulate("PM-241", release=release, open_time=0.08 * SPACING_A ** 2 / D_A, max_time=8.0)
    after_start = np.asarray(a.t) > 0.08 * SPACING_A ** 2 / D_A  # the initial block has closed
    assert a.series["sites_open"][after_start].max() == 1.0
    assert a.series["sites_open"][after_start].min() == 0.0

    b = simulate("PM-241", **FIG_2B, sites=150, initial_sites=8, scan_step=0.02, max_time=600.0)
    fired = b.events["firing_time"]
    # sites open at the moment site j fires, for sites well inside the array
    counts = [int(np.count_nonzero((fired <= fired[j]) & (fired[j] < fired + TAU_B))) for j in range(80, 140)]
    expected = 1.0 + b.scalars["wave_speed"] * TAU_B / SPACING_B
    assert expected == pytest.approx(16.6, abs=0.05)
    assert set(counts) <= {math.floor(expected), math.ceil(expected)}
    assert b.scalars["largest_sites_open"] in (math.floor(expected), math.ceil(expected))


@pytest.mark.parametrize("beta", [0.0, 0.1, 5.0])
def test_no_wave_below_the_release_needed(beta: float) -> None:
    """'There is no solution to Eq. 3 if Gamma < 1 ... waves will not propagate
    if the release concentration is not sufficient to bring the neighboring
    sites up to threshold': however many sites start together, none further
    fires.  A block of sites firing together raises the next site to less than
    Gamma / 2 (the sum of the kernels at distances 1, 2, ... is below half the
    integral of the kernel), so it cannot start a wave for Gamma <= 2 either."""
    unit = 2.0 ** 2 / 10.0
    for gamma in (0.95, 1.9):
        # 20 sites spread over their own length in about 20^2 / 2 time units; the run covers that
        run = simulate("PM-241", **_scaled(gamma, beta), sites=30, initial_sites=20, scan_step=0.02,
                       max_time=300.0 * unit)
        assert run.scalars["final_sites_fired"] == 20.0 and run.scalars["propagated"] == 0.0
        assert run.scalars["wave_speed"] == 0.0
        assert max(run.series["concentration_ahead"]) < min(1.0, gamma / 2.0)
    with pytest.raises(ValueError, match="no steady wave"):
        analytic.fdf_wave_speed(0.95, beta)
