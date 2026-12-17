"""Verification of PM-221, the Epileptor, against Jirsa, Stacey, Quilichini,
Ivanov, Bernard, Brain 137, 2210 (2014).

The source publishes no number for a simulated quantity, so the checks are:
an independent integration of the equations in the integral form of the main
text (the engine carries the integral as a sixth variable, the form of the
supplementary material); the resting state and the critical excitability,
calculated by hand from the equations; what the source states in words
(seizures recur by themselves, the baseline shifts at onset, the discharges
come in groups whose pauses lengthen towards the offset); and the strength of the noise, against the
exact variance of a linear equation of the model.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from unde import analytic, simulate
from unde.engines.e4_seizure import SOURCE_START, epileptor_rhs

QUIET = {"noise1": 0.0, "noise2": 0.0}
# the line of values under the equations of the source
X0, Y0, TAU0, TAU2, I1, I2, GAMMA = -1.6, 1.0, 2857.0, 10.0, 3.1, 0.45, 0.01


def main_text_form(t: float, y: np.ndarray, x0: float) -> list[float]:
    """The five equations as printed, with g(x1) = int exp(-gamma (t - s)) x1(s) ds
    carried as dg/dt = x1 - gamma g (the derivative of that integral)."""
    x1, y1, z, x2, y2, g = y
    f1 = x1 ** 3 - 3 * x1 ** 2 if x1 < 0 else (x2 - 0.6 * (z - 4) ** 2) * x1
    f2 = 0.0 if x2 < -0.25 else 6 * (x2 + 0.25)
    return [y1 - f1 - z + I1,
            Y0 - 5 * x1 ** 2 - y1,
            (4 * (x1 - x0) - z) / TAU0,
            -y2 + x2 - x2 ** 3 + I2 + 0.002 * g - 0.3 * (z - 3.5),
            (-y2 + f2) / TAU2,
            x1 - GAMMA * g]


def test_matches_independent_integration_of_the_integral_form() -> None:
    end = 150.0
    run = simulate("PM-221", max_time=end, **QUIET)
    ref = solve_ivp(main_text_form, (0.0, end), [*SOURCE_START, 0.0], method="LSODA", rtol=1e-11,
                    atol=1e-13, args=(X0,), t_eval=run.t)
    assert ref.success
    for i, name in enumerate(("x1", "y1", "z", "x2", "y2")):
        assert np.abs(run.series[name] - ref.y[i]).max() < 2e-5, name
    # the running mean is gamma times the integral
    assert np.abs(run.series["x1_running_mean"] - GAMMA * ref.y[5]).max() < 2e-5
    assert np.allclose(run.series["x1_plus_x2"], run.series["x1"] + run.series["x2"])
    # the trajectory is not trivial: fast discharges cross zero many times
    assert np.count_nonzero(np.diff(np.sign(ref.y[0])) != 0) > 10


def test_settles_on_the_resting_state_below_the_critical_excitability() -> None:
    x0 = -2.5
    # by hand: y1 = y0 - 5 x1^2, z = 4 (x1 - x0), and x1 < 0 solves
    # 0 = y1 - (x1^3 - 3 x1^2) - z + I_rest1
    roots = np.roots([1.0, 2.0, 4.0, -4.0 * x0 - Y0 - I1])
    x1 = float(roots[np.abs(roots.imag) < 1e-12].real[0])
    assert x1 < -4.0 / 3.0
    rest = analytic.epileptor_resting_state(x0)
    assert np.allclose(rest, (x1, Y0 - 5 * x1 ** 2, 4 * (x1 - x0)), rtol=1e-12)
    assert np.allclose(epileptor_rhs(0.0, np.array([*rest, -1.0, 0.0, 0.0]),
                                     {"x0": x0, "y0": Y0, "tau0": TAU0, "tau2": TAU2, "i_rest1": I1,
                                      "i_rest2": I2, "gamma": GAMMA})[:3], 0.0, atol=1e-12)
    run = simulate("PM-221", max_time=30000.0, x0=x0, **QUIET)
    for name, value in zip(("x1", "y1", "z"), rest, strict=True):
        assert abs(run.scalars[f"final_{name}"] - value) < 1e-6, name
    assert run.scalars["resting_x1"] == rest[0]
    # the second pair rests too: y2 = f2(x2) = 0 with x2 below -0.25
    assert run.scalars["final_y2"] == 0.0 or abs(run.scalars["final_y2"]) < 1e-9
    assert run.scalars["final_x2"] < -0.25


def test_seizures_recur_above_the_critical_excitability_and_not_below() -> None:
    critical = analytic.epileptor_critical_excitability()
    # the fold of the fast subsystem: z = y0 + I1 - x1^3 - 2 x1^2 turns at x1 = -4/3
    assert abs(critical - (-4.0 / 3.0 - (Y0 + I1 + 64.0 / 27.0 - 32.0 / 9.0) / 4.0)) < 1e-12
    assert -2.07 < critical < -2.06
    below = simulate("PM-221", max_time=12000.0, x0=critical - 0.04, **QUIET)
    above = simulate("PM-221", max_time=12000.0, x0=critical + 0.06, **QUIET)
    # the run starts inside a seizure; below the critical value none follows it
    assert below.scalars["seizures"] <= 1
    assert np.all(below.series["x1_running_mean"][below.t > 3000.0] < -1.0)
    assert above.scalars["seizures"] >= 4
    # the source's own values: seizures of one length recurring at one interval
    run = simulate("PM-221", max_time=12000.0, **QUIET)
    assert run.scalars["seizures"] >= 6
    assert 800.0 < run.scalars["mean_seizure_length"] < 1000.0
    assert 1750.0 < run.scalars["mean_time_between_seizure_starts"] < 1950.0


def test_baseline_shift_and_slowing_of_discharges() -> None:
    """'the SLE occurs with a rapid and large shift of the potential' (caption of
    Fig. 5), and the discharges slow down towards the offset (the homoclinic
    bifurcation; section 'Logarithmic scaling of interspike intervals').  Only
    the lengthening is checked here, not the logarithmic law."""
    run = simulate("PM-221", max_time=8000.0, **QUIET)
    signal, mean = run.series["x1_plus_x2"], run.series["x1_running_mean"]
    use = run.t > 300.0
    inside, outside = use & (mean > -0.2), use & (mean < -1.3)
    assert inside.sum() > 40 and outside.sum() > 40
    assert signal[inside].mean() - signal[outside].mean() > 1.5
    # z falls between seizures and rises during them
    z = run.series["z"]
    k = np.flatnonzero(inside[:-1] & inside[1:])
    assert np.mean(z[k + 1] - z[k]) > 0
    k = np.flatnonzero(outside[:-1] & outside[1:])
    assert np.mean(z[k + 1] - z[k]) < 0

    # one seizure in full detail, from the engine's right-hand side: the times at which
    # x1 rises through zero are the discharges.  They come in groups of three to six,
    # some 4 time units apart; the pauses between the groups are what lengthens
    c = {"x0": X0, "y0": Y0, "tau0": TAU0, "tau2": TAU2, "i_rest1": I1, "i_rest2": I2,
         "gamma": GAMMA}
    sol = solve_ivp(epileptor_rhs, (0.0, 1200.0), [*SOURCE_START, 0.0], method="DOP853", rtol=1e-9,
                    atol=1e-12, args=(c,), dense_output=True)
    t = np.linspace(0.0, 1200.0, 240001)
    x1 = sol.sol(t)[0]
    spikes = t[1:][(x1[:-1] < 0) & (x1[1:] >= 0)]
    gaps = np.diff(spikes)
    assert spikes.size > 60 and spikes[-1] < 1100.0  # the seizure has ended inside the window
    assert np.all((gaps < 7.5) | (gaps > 9.0)), "discharges inside a group, or a pause between groups"
    pauses = gaps[gaps > 9.0]
    assert pauses.size >= 12
    assert np.all(np.diff(pauses[-8:]) > 0), "each of the last pauses is longer than the one before"
    assert pauses[-1] > 4.0 * np.median(pauses[:5])


def test_noise_strength_of_the_fixed_step_scheme() -> None:
    """At rest x2 stays below -0.25, where the equation of y2 is linear and
    involves no other variable: dy2/dt = -y2 / tau2 + noise.  Its stationary
    variance is exactly (noise variance per unit time) * tau2 / 2."""
    strength = 1e-4
    values = []
    for seed in range(5):
        run = simulate("PM-221", max_time=4000.0, x0=-2.5, noise1=0.0, noise2=strength, seed=seed,
                       initial=[-1.69, -13.4, 3.22, -1.0, 0.0])
        assert run.series["x2"].max() < -0.25
        values.append(run.series["y2"][run.t > 100.0])
    sample = np.concatenate(values)
    expected = strength * TAU2 / 2.0
    # about 970 values 20 time units (two time constants) apart: the estimate of the
    # variance has a relative standard deviation of sqrt(2 / 970) = 4.5 %; allow 3.5 of them
    assert abs(sample.mean()) < 4.0 * np.sqrt(expected / sample.size)
    assert abs(np.mean(sample ** 2) / expected - 1.0) < 0.16
    # runs with different seeds differ, runs with the same seed do not
    again = simulate("PM-221", max_time=200.0, seed=3)
    same = simulate("PM-221", max_time=200.0, seed=3)
    other = simulate("PM-221", max_time=200.0, seed=4)
    assert np.array_equal(again.series["x1"], same.series["x1"])
    assert not np.array_equal(again.series["x1"], other.series["x1"])


def test_fixed_step_scheme_agrees_with_adaptive_integration() -> None:
    """With a noise too weak to matter the fixed-step scheme must give what the
    adaptive integration gives without noise."""
    exact = simulate("PM-221", max_time=4000.0, **QUIET)
    stepped = simulate("PM-221", max_time=4000.0, noise1=1e-30, noise2=0.0)
    assert np.abs(exact.series["z"] - stepped.series["z"]).max() < 0.01
    assert np.abs(exact.series["x1_running_mean"] - stepped.series["x1_running_mean"]).max() < 0.05
    assert exact.scalars["seizures"] == stepped.scalars["seizures"] == 3
    finer = simulate("PM-221", max_time=4000.0, noise1=1e-30, noise2=0.0, dt=0.02)
    assert (np.abs(exact.series["z"] - finer.series["z"]).max()
            < 0.5 * np.abs(exact.series["z"] - stepped.series["z"]).max())
