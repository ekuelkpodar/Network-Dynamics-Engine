"""PM-275 Lorenz-96 (Lorenz and Emanuel 1998) against results that do not come
from the engine: Eq. 1 on five sites worked by hand, the conservation of energy
by the quadratic terms, the growth and drift of a small wave (Eq. 6), the
critical forcing, the regular westward wave below F = 4, and the numbers the
source publishes for F = 8 and F = 10: mean 2.3 and standard deviation 3.6,
Eq. 2, the error-doubling times, the saturation of the error, the number of
positive Lyapunov exponents and the fractional dimension."""

from __future__ import annotations

import cmath
import math

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from unde import analytic, ensemble, simulate
from unde.engines.e4_boxes import lorenz96_tendency
from unde.engines.e4_ode import SYSTEMS

MODEL = "PM-275"
QUIET = {"twin_offset": 0.0}
#: time units over which the Lyapunov exponents are averaged, by forcing
DURATION = {8.0: 1000.0, 10.0: 3000.0}


def test_right_hand_side_is_equation_1_on_five_sites() -> None:
    """X = (1, 2, 3, 4, 5), F = 8, with X_0 = X_5, X_-1 = X_4 and X_6 = X_1:
    site 1: (2 - 4) 5 - 1 + 8 = -3;   site 2: (3 - 5) 1 - 2 + 8 = 4;
    site 3: (4 - 1) 2 - 3 + 8 = 11;   site 4: (5 - 2) 3 - 4 + 8 = 13;
    site 5: (1 - 3) 4 - 5 + 8 = -5."""
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    by_hand = [-3.0, 4.0, 11.0, 13.0, -5.0]
    assert lorenz96_tendency(x, 8.0) == pytest.approx(by_hand, abs=1e-14)
    # the system the engine integrates: the solution, a twin, then time and two integrals
    twin = x[::-1].copy()
    state = np.concatenate([x, twin, [0.7, 0.1, 0.2]])
    rate = SYSTEMS["lorenz96"].rhs(0.0, state, {"n": 5, "F": 8.0})
    assert rate[:5] == pytest.approx(by_hand, abs=1e-14)
    # the twin (5, 4, 3, 2, 1): site 1: (4 - 2) 1 - 5 + 8 = 5; site 2: (3 - 1) 5 - 4 + 8 = 14;
    # site 3: (2 - 5) 4 - 3 + 8 = -7; site 4: (1 - 4) 3 - 2 + 8 = -3; site 5: (5 - 3) 2 - 1 + 8 = 11
    assert rate[5:10] == pytest.approx([5.0, 14.0, -7.0, -3.0, 11.0], abs=1e-14)
    assert rate[10:] == pytest.approx([1.0, 3.0, 11.0], abs=1e-14)  # 1, mean of X, mean of X^2


def test_quadratic_terms_conserve_the_energy() -> None:
    """Property 1 of Sec. 2: sum_j X_j (X_{j+1} - X_{j-2}) X_{j-1} = 0, so
    d/dt sum X^2 / 2 = -sum X^2 + F sum X."""
    rng = np.random.default_rng(5)
    for sites in (4, 7, 40):
        x = rng.normal(2.0, 4.0, sites)
        rate = lorenz96_tendency(x, 8.0)
        assert float(x @ (rate + x - 8.0)) == pytest.approx(0.0, abs=1e-9)
        assert float(x @ rate) == pytest.approx(float(-x @ x + 8.0 * x.sum()), rel=1e-12)


def test_steady_state_stays_and_a_small_wave_follows_equation_6() -> None:
    """X_j = F is steady.  A wave eps cos(kj) on it becomes Re[p(t) exp(ikj)] with
    p(t) = eps exp{[(e^{ik} - e^{-2ik}) F - 1] t}: for k = 2 pi / 5 and F = 2 the
    amplitude grows at the rate (cos k - cos 2k) F - 1 = 1.236 and the phase
    advances at (sin k + sin 2k) F = 3.078, a westward drift."""
    sites, forcing, eps, t_end = 40, 2.0, 1e-7, 4.0
    still = simulate(MODEL, None, {"forcing": forcing, **QUIET}, initial=np.full(sites, forcing),
                     max_time=t_end)
    assert still.events["x"] == pytest.approx(forcing, abs=1e-12)
    k = 2 * math.pi / 5
    j = np.arange(1, sites + 1)
    run = simulate(MODEL, None, {"forcing": forcing, **QUIET},
                   initial=forcing + eps * np.cos(k * j), max_time=t_end)
    amplitude = 2.0 / sites * complex(np.sum((run.events["x"] - forcing) * np.exp(-1j * k * j)))
    rate = complex((math.cos(k) - math.cos(2 * k)) * forcing - 1.0,
                   (math.sin(k) + math.sin(2 * k)) * forcing)
    assert rate.real == pytest.approx(1.2361, abs=1e-4) and rate.imag == pytest.approx(3.0777, abs=1e-4)
    expected = eps * cmath.exp(rate * t_end)
    # the amplitude has grown 140-fold to 1.4e-5; terms of second order are of that relative size
    assert abs(amplitude - expected) < 1e-4 * abs(expected)
    assert analytic.lorenz96_growth_rate(forcing, k) == pytest.approx(rate, abs=1e-12)


def test_critical_forcing_and_velocities_of_section_2() -> None:
    """'unstable ... when F exceeds 8/9'; for J = 40 wavenumber 8 grows 'when F
    exceeds ... (4/5)^(1/2) = 0.894'; the incipient waves move with velocity
    -1.09 and group velocity +1.17; numerically 'the steady solution becomes
    unstable when F exceeds 0.895'."""
    assert analytic.lorenz96_critical_forcing() == pytest.approx(8.0 / 9.0)
    assert analytic.lorenz96_critical_forcing(40) == pytest.approx(math.sqrt(0.8), abs=1e-12)
    assert round(analytic.lorenz96_critical_forcing(40), 3) == 0.894
    c, c_g = analytic.lorenz96_wave_velocities(0.894, 2 * math.pi / 5)
    assert round(c, 2) == -1.09 and round(c_g, 2) == 1.17
    # 'even when F just exceeds 2.0, the steady solution is unstable with respect to
    # wavenumbers 4 through 12 simultaneously'
    assert analytic.lorenz96_unstable_wavenumbers(40, 2.001) == list(range(4, 13))
    assert analytic.lorenz96_unstable_wavenumbers(40, 0.9) == [8]
    # the runs: the spread over the sites falls at F = 0.89 and rises at F = 0.90, from the
    # start of Fig. 1 (late in the run, when only wavenumber 8 is left) ...
    k = 2 * math.pi / 5
    j = np.arange(1, 41)
    for forcing, grows in ((0.89, False), (0.90, True)):
        run = simulate(MODEL, None, {"forcing": forcing, "start": "steady-perturbed", **QUIET},
                       max_time=400.0)
        assert bool(run.series["sd"][200] > run.series["sd"][100]) is grows
        # ... and for a wave with 8 crests of amplitude 0.001 at the rate of Eq. 6, which is
        # -0.0050 and +0.0062: over 200 time units the logarithm changes by -0.99 and +1.24
        # (terms of second order and the integrator change this by less than 0.001)
        wave = simulate(MODEL, None, {"forcing": forcing, **QUIET},
                        initial=forcing + 1e-3 * np.cos(k * j), max_time=200.0)
        rate = (math.cos(k) - math.cos(2 * k)) * forcing - 1.0
        change = math.log(wave.series["sd"][-1] / wave.series["sd"][0])
        assert change == pytest.approx(rate * 200.0, abs=1e-3)


@pytest.mark.parametrize("forcing", [1.5, 3.0])
def test_below_4_a_regular_wave_with_8_crests_travels_westward(forcing: float) -> None:
    """Sec. 3: 'When F < 4.0, the perturbations ultimately develop into a perfect
    wavenumber 8, progressing westward.'  From the start of Fig. 1."""
    params = {"forcing": forcing, "start": "steady-perturbed", **QUIET}

    first = np.asarray(simulate(MODEL, None, params, max_time=300.0).events["x"])
    power = np.abs(np.fft.rfft(first - first.mean())) ** 2
    assert power[[8, 16]].sum() / power.sum() > 1 - 1e-9  # 8 crests and their overtone only
    assert first == pytest.approx(np.roll(first, 5), abs=1e-4)  # the pattern repeats every 5 sites

    def after(time: float) -> np.ndarray:  # the state `time` later
        return np.asarray(simulate(MODEL, None, params, initial=first, max_time=time).events["x"])

    def distance(state: np.ndarray, shift: int) -> float:
        """Between a state and the first state moved `shift` sites west."""
        return float(np.sqrt(np.mean((state - np.roll(first, -shift)) ** 2)))

    def best_time(shift: int, states: list[np.ndarray]) -> tuple[float, float]:
        """The time at which the state is closest to the first one moved `shift` sites
        west, and that distance: the best time of the grid, then refined."""
        coarse = times[int(np.argmin([distance(state, shift) for state in states]))]
        found = minimize_scalar(lambda t: distance(after(t), shift), method="bounded",
                                bounds=(coarse - step, coarse + step), options={"xatol": 1e-6})
        return float(found.x), float(found.fun)

    # X_j = A cos(kj + W t) has its crests moving to lower j (westward) when W > 0, and its
    # Fourier coefficient at k turns as exp(iWt); a first estimate of the speed W / k
    k = 2 * math.pi / 5
    turn = float(np.angle(np.fft.rfft(after(0.05))[8] / np.fft.rfft(first)[8]))
    assert turn > 0.02
    one_site = k * 0.05 / turn
    # a wave moving west is one site further west after the time 1/speed, and one site
    # further east (four sites west: the pattern repeats every five) only after 4/speed
    step = 0.2 * one_site
    times = step * np.arange(1, 24)
    states = [after(t) for t in times]
    west, west_distance = best_time(1, states)
    east, east_distance = best_time(-1, states)
    assert east == pytest.approx(4 * west, rel=1e-3)
    # at those times the match is exact: the wave moves without changing shape
    assert west_distance < 1e-3 * first.std() and east_distance < 1e-3 * first.std()


@pytest.mark.slow
def test_long_term_mean_and_spread_for_forcing_8() -> None:
    """Sec. 3: 'Extended integrations indicate that mean X = 2.3 and sigma = 3.6,
    values well within the theoretical bounds' [0, F] and [0, F/2]; and Eq. 2, the
    long-term mean of X^2 equals F times the long-term mean of X.  Six runs to
    time 400, each averaged over its second half; the published two digits are
    compared with allowance for three standard errors of the six (measured here:
    mean 2.340 with a standard error of 0.013, spread 3.639 with 0.006)."""
    runs = ensemble(MODEL, None, QUIET, n=6, max_time=400.0, seed=3)
    for name, published in (("late_mean", 2.3), ("late_sd", 3.6)):
        values = np.asarray(runs.scalars[name], np.float64)
        standard_error = float(values.std(ddof=1) / math.sqrt(values.size))
        assert standard_error < 0.02  # well below the half-width 0.05 of the published digits
        assert abs(float(values.mean()) - published) < 0.05 + 3 * standard_error
    mean = np.asarray(runs.scalars["late_mean"], np.float64)
    spread = np.asarray(runs.scalars["late_sd"], np.float64)
    assert np.all((mean >= 0.0) & (mean <= 8.0)) and np.all((spread >= 0.0) & (spread <= 4.0))
    # Eq. 2 holds up to the change of the energy per site over the 200 time units
    # averaged, divided by 200; the energy per site, mean of X^2 / 2, stays below F^2 / 2
    ratio = np.asarray(runs.scalars["late_energy_ratio"], np.float64)
    assert np.all(np.abs(ratio - 1.0) < 32.0 / 200.0 / (8.0 * mean))


@pytest.mark.slow
def test_small_errors_double_in_about_two_days_and_saturate() -> None:
    """Sec. 3: 'The leading Lyapunov exponent corresponds to a doubling time of
    0.42 units, or 2.1 days ... Systematic growth ceases, and "saturation" occurs,
    when the error in each variable reaches sigma sqrt(2), or 5.1.'  Measured on
    the twin of 24 runs: the mean growth rate of its distance while small, and
    the root-mean-square distance over the second half of the run."""
    runs = ensemble(MODEL, None, {}, n=24, max_time=40.0, seed=11)
    rate = math.log(2.0) / np.asarray(runs.scalars["error_doubling_time"], np.float64)
    assert np.all(np.isfinite(rate))
    standard_error = float(rate.std(ddof=1) / math.sqrt(rate.size))
    assert abs(float(rate.mean()) - math.log(2.0) / 0.42) < 3 * standard_error
    assert standard_error < 0.1  # 6 per cent of the rate: the check is not empty
    late = np.asarray(runs.scalars["late_twin_error"], np.float64)  # one value per run, t from 20 to 40
    level, level_error = float(late.mean()), float(late.std(ddof=1) / math.sqrt(late.size))
    assert level_error < 0.05
    assert abs(level - 5.1) < 0.05 + 3 * level_error


@pytest.mark.parametrize(("forcing", "days", "positive", "dimension"),
                         [(8.0, 2.1, 13, 27.1), (10.0, 1.5, 14, 29.4)])
def test_lyapunov_exponents_published_in_section_3(forcing: float, days: float, positive: int,
                                                   dimension: float) -> None:
    """F = 8: doubling time 2.1 days, '13 positive Lyapunov exponents, while the
    fractional dimension of the attractor, as estimated from the formula of
    Kaplan and Yorke (1979), is about 27.1'.  F = 10: 'the doubling time is
    decreased to 1.5 days ... 14 positive exponents and a fractional dimension of
    about 29.4'.  One time unit is 5 days."""
    lam = analytic.lorenz96_lyapunov_exponents(40, forcing, duration=DURATION[forcing],
                                               transient=50.0, seed=2)
    # the published digits, with allowance for the spread of the estimate between starts
    # (measured over several starts: 0.02 days and 0.02 in the dimension)
    assert abs(5.0 * math.log(2.0) / lam[0] - days) < 0.05 + 3 * 0.02
    assert abs(analytic.lorenz96_kaplan_yorke_dimension(lam) - dimension) < 0.05 + 3 * 0.02
    # one exponent is zero (a shift along the solution); it is the one closest to zero
    zero = int(np.argmin(np.abs(lam)))
    assert abs(lam[zero]) < 0.01 and zero == positive
    # the divergence of Eq. 1 is -1 per site: the exponents add up to -J
    # (the fourth-order scheme with a step of 0.05 gives -40.01 and -40.04)
    assert float(lam.sum()) == pytest.approx(-40.0, abs=0.06)


def test_kaplan_yorke_formula_on_a_spectrum_done_by_hand() -> None:
    """Exponents (1, 0, -4): the first two sum to 1, all three to -3, so the
    dimension is 2 + 1/4."""
    assert analytic.lorenz96_kaplan_yorke_dimension(np.array([0.0, -4.0, 1.0])) == pytest.approx(2.25)
    assert analytic.lorenz96_kaplan_yorke_dimension(np.array([-1.0, -2.0])) == 0.0
    assert analytic.lorenz96_kaplan_yorke_dimension(np.array([1.0, 0.5])) == 2.0
