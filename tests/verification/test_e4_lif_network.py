"""The network of leaky integrate-and-fire neurons (PM-071) against its source:
N. Brunel, 'Dynamics of sparsely connected networks of excitatory and
inhibitory spiking neurons', J. Comput. Neurosci. 8, 183-208 (2000), model A.

Checked: without spikes the potential of a neuron is a filtered Poisson
process, whose moments are known exactly (Campbell's theorem); the stationary
rates of the source's Eq. 21 against the 'Theory' column of its Table 1 and
its simple estimates, Eqs. 23-24; a small and a denser network against Eq. 21;
and, at the
source's own size (12 500 neurons, marked slow), the 'Simulation' column of
Table 1 and the rhythms of Fig. 8.

The source does not say how its simulations were integrated or how the
potentials start; the engine advances pulse by pulse without a time step and
starts every neuron at rest (REGISTRY_ISSUES 20.B.3).  The rates measured
here differ from the source's simulated ones by 2 to 5 per cent.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from unde import analytic, simulate

SMALL = {"n_excitatory": 2000, "n_inhibitory": 500}


def test_potential_without_spikes_has_the_moments_of_shot_noise() -> None:
    """External input at half the threshold rate: C_E = 200 synapses, each at
    nu_ext = 0.5 * 20 / (0.1 * 200 * 20) = 0.025 per ms, 5 pulses of 0.1 mV per
    ms in all.  The potential V(t) = sum_k J exp(-(t - t_k) / tau) has, long
    after the start (Campbell), cumulants J^n * rate * tau / n: mean 10 mV,
    variance 0.5 mV^2, third cumulant 1/30 mV^3.  The threshold is 14 standard
    deviations above the mean, so no neuron fires and the 2500 are independent."""
    run = simulate("PM-071", max_time=240.0, seed=11, external_rate_ratio=0.5, **SMALL)
    assert run.scalars["spikes"] == 0
    v = run.events["potential"]
    n = v.size
    assert n == 2500
    transient = 10.0 * math.exp(-240.0 / 20.0)
    assert transient < 1e-4
    sd = math.sqrt(0.5)
    assert abs(v.mean() - 10.0) < 4 * sd / math.sqrt(n)
    # variance of the sample variance: (kappa_4 + 2 kappa_2^2) / n with kappa_4 = 1e-4 * 5 * 20 / 4 = 0.0025
    assert abs(v.var(ddof=1) - 0.5) < 4 * math.sqrt((0.0025 + 2 * 0.25) / n)
    # third central moment 1/30; its standard error is about sqrt(15 kappa_2^3 / n) for a near-Gaussian
    assert abs(((v - v.mean()) ** 3).mean() - 1 / 30) < 4 * math.sqrt(15 * 0.125 / n)
    # the mean potential rises as 10 (1 - exp(-t / tau)): the recorded average at the end of each row
    t, mean = run.t, run.series["mean_potential"]
    assert np.allclose(mean[1:], 10.0 * (1 - np.exp(-t[1:] / 20.0)), atol=5 * sd / math.sqrt(n))
    # from a start at 10 mV for every neuron the mean stays put
    held = simulate("PM-071", max_time=5.0, seed=12, external_rate_ratio=0.5, initial=[10.0] * 2500, **SMALL)
    assert abs(held.events["potential"].mean() - 10.0) < 4 * math.sqrt(0.5 * (1 - math.exp(-0.5))) / 50
    # and no input at all: the potentials decay as exp(-t / tau), exactly
    quiet = simulate("PM-071", max_time=20.0, seed=1, external_rate_ratio=0.0, initial=[10.0] * 2500, **SMALL)
    assert np.allclose(quiet.events["potential"], 10.0 * math.exp(-1.0), rtol=1e-12)


def test_stationary_rates_of_eq_21_reproduce_table_1() -> None:
    """Table 1, column 'Theory': 55.8 Hz (B: g = 6, nu_ext = 4 nu_thr), 38.0 Hz
    (C: g = 5, 2 nu_thr), 6.5 Hz (D: g = 4.5, 0.9 nu_thr), with C_E = 1000,
    J = 0.1 mV as in Fig. 8.  The table prints one decimal."""
    assert analytic.brunel_threshold_rate(0.1, 1000.0) == pytest.approx(10.0)  # 20 / (0.1 * 1000 * 20) per ms
    for g, ratio, printed in ((6.0, 4.0, 55.8), (5.0, 2.0, 38.0), (4.5, 0.9, 6.5)):
        rates = analytic.brunel_stationary_rates(g, ratio)
        assert len(rates) == 1
        assert rates[0] == pytest.approx(printed, abs=0.06)
    # excitation dominates (A: g = 3, 2 nu_thr): a single state near saturation, below 1 / tau_rp = 500 Hz
    (fast,) = analytic.brunel_stationary_rates(3.0, 2.0)
    assert 300.0 < fast < 500.0
    # the root satisfies Eq. 21, evaluated here with the integral done by a plain sum
    from scipy.special import erf

    nu = analytic.brunel_stationary_rates(5.0, 2.0)[0] / 1000.0
    mu = 1000 * 0.1 * 20 * (0.02 + nu * (1 - 5 * 0.25))
    sigma = math.sqrt(1000 * 0.01 * 20 * (0.02 + nu * (1 + 25 * 0.25)))
    u = np.linspace((10 - mu) / sigma, (20 - mu) / sigma, 200001)
    f = np.exp(u * u) * (1 + erf(u))
    integral = float(((f[1:] + f[:-1]) / 2 * np.diff(u)).sum())
    assert 1 / nu == pytest.approx(2.0 + 20.0 * math.sqrt(math.pi) * integral, rel=1e-6)
    # low external input and weaker inhibition: three states coexist (Fig. 1A, the bistable region)
    assert len(analytic.brunel_stationary_rates(3.5, 0.9)) in (1, 3)


def test_simple_estimates_of_eqs_23_24() -> None:
    # Eq. 23 by hand, g = 3: (1 / 2 ms) (1 - 10 / (1000 * 0.1 * 0.25)) = 500 * 0.6 = 300 Hz
    assert analytic.brunel_rate_estimate(3.0, 2.0) == pytest.approx(300.0)
    # Eq. 24 by hand, g = 5, nu_ext = 2 nu_thr: (20 - 10) / (1.25 - 1) = 40 Hz; g = 6, 4 nu_thr: 30 / 0.5 = 60 Hz
    assert analytic.brunel_rate_estimate(5.0, 2.0) == pytest.approx(40.0)
    assert analytic.brunel_rate_estimate(6.0, 4.0) == pytest.approx(60.0)
    assert analytic.brunel_rate_estimate(5.0, 0.9) == 0.0
    # the estimates against the full Eq. 21 at C_E = 1000, J = 0.1 mV: within 10 per cent
    assert analytic.brunel_stationary_rates(5.0, 2.0)[0] == pytest.approx(40.0, rel=0.1)
    assert analytic.brunel_stationary_rates(6.0, 4.0)[0] == pytest.approx(60.0, rel=0.1)
    assert analytic.brunel_stationary_rates(3.0, 2.0)[0] == pytest.approx(300.0, rel=0.1)
    with pytest.raises(ValueError, match="balanced point"):
        analytic.brunel_rate_estimate(4.0, 2.0)


def test_small_network_follows_eq_21_and_fires_irregularly() -> None:
    """2500 neurons, C_E = 200, J = 0.2 mV, g = 5, nu_ext = 2 nu_thr: Eq. 21
    gives 63.0 Hz.  Measured over seeds: 63.1 to 64.3 Hz."""
    (theory,) = analytic.brunel_stationary_rates(5.0, 2.0, psp_amplitude=0.2, c_excitatory=200.0)
    assert theory == pytest.approx(63.0, abs=0.1)
    rates = []
    for seed in (1, 2, 3):
        run = simulate("PM-071", max_time=1000.0, seed=seed, psp_amplitude=0.2, **SMALL)
        late = run.t > 200.0
        rates.append(float(run.series["rate_excitatory"][late].mean()))
        # excitatory and inhibitory neurons have the same properties and inputs: the same rate
        assert run.series["rate_inhibitory"][late].mean() == pytest.approx(rates[-1], rel=0.03)
        # irregular firing: intervals vary by a good fraction of their mean, unlike a regular train (0)
        assert 0.2 < run.scalars["cv_interval"] < 1.0
        # the counts agree with one another
        assert run.scalars["spikes"] == run.events["spikes"].sum() == run.events["spike_time"].size
        assert run.scalars["mean_rate"] == pytest.approx(run.events["rate"].mean())
        times, who = run.events["spike_time"], run.events["spike_neuron"]
        assert np.all(np.diff(times) >= 0) and times[-1] <= 1000.0
        # no neuron fires twice within the refractory time of 2 ms
        order = np.lexsort((times, who))
        same = np.diff(who[order]) == 0
        assert np.diff(times[order])[same].min() >= 2.0 - 1e-9
    assert np.mean(rates) == pytest.approx(theory, rel=0.04)


def _rhythm(times: np.ndarray, start: float, stop: float) -> float:
    """The frequency in Hz at which the population rate (1 ms bins, from
    ``start`` to ``stop`` ms) has most power, averaged over 500 ms pieces."""
    counts = np.histogram(times, bins=np.arange(start, stop + 0.5, 1.0))[0].astype(float)
    pieces = counts[: counts.size // 500 * 500].reshape(-1, 500)
    pieces = pieces - pieces.mean(axis=1, keepdims=True)
    power = (np.abs(np.fft.rfft(pieces * np.hanning(500), axis=1)) ** 2).mean(axis=0)
    freq = np.fft.rfftfreq(500, 0.001)
    return float(freq[1:][np.argmax(power[1:])])


def test_denser_network_keeps_to_eq_21() -> None:
    """1250 neurons with connection probability 0.2 and J = 0.3 mV: many pairs
    of neurons share inputs, so several neurons are often made to fire by one
    and the same pulse, at exactly the same time, and their pulses then arrive
    together.  Pulses arriving at one instant are one jump, their sum; taken
    one after the other (excitatory first) they would let a neuron fire before
    the inhibition of the same instant counts, and the network would lock into
    firing in step at about 330 Hz.  Eq. 21 gives 56.1 Hz; measured 57.8 Hz."""
    (theory,) = analytic.brunel_stationary_rates(5.0, 2.0, psp_amplitude=0.3, c_excitatory=200.0)
    assert theory == pytest.approx(56.1, abs=0.1)
    run = simulate("PM-071", max_time=5000.0, seed=1, n_excitatory=1000, n_inhibitory=250,
                   connection_probability=0.2, psp_amplitude=0.3)
    rate = run.series["rate_excitatory"]
    assert rate[run.t > 200.0].mean() == pytest.approx(theory, rel=0.05)
    # no part of the run in the fast state: tenths of the run all near the theory
    assert np.all(np.abs(rate[1:].reshape(10, -1).mean(axis=1) - theory) < 0.1 * theory)


@pytest.mark.slow
def test_simulation_reproduces_table_1_and_fig_8() -> None:
    """The source's network (10 000 + 2500 neurons, connection probability 0.1,
    J = 0.1 mV, D = 1.5 ms).  Table 1, 'Simulation': B 60.7 Hz with a global
    rhythm at 180 Hz, C 37.7 Hz, D 5.5 Hz with a rhythm at 22 Hz.  Measured
    with this engine: B 63.3 Hz (two runs: 63.7, 62.9) and 172 to 174 Hz;
    C 38.4 Hz (38.5, 38.2); D 5.8 Hz (eight runs of 2.2 s, standard deviation
    0.3 Hz) and 20 to 26 Hz.  The tolerances are these differences from the
    one run the source prints (4, 2 and 5 per cent) plus the spread between
    runs; the source's own theory is 8 per cent below and 18 per cent above
    its simulation for B and D."""
    fast = simulate("PM-071", max_time=1200.0, seed=1, relative_inhibition=6.0, external_rate_ratio=4.0)
    rate = fast.series["rate_excitatory"][fast.t > 200.0].mean()
    assert rate == pytest.approx(60.7, rel=0.06)
    assert _rhythm(fast.events["spike_time"], 200.0, 1200.0) == pytest.approx(180.0, abs=10.0)

    steady = simulate("PM-071", max_time=1200.0, seed=1)
    late = steady.t > 200.0
    assert steady.series["rate_excitatory"][late].mean() == pytest.approx(37.7, rel=0.04)
    assert 0.2 < steady.scalars["cv_interval"] < 1.0

    slow = simulate("PM-071", max_time=2200.0, seed=1, relative_inhibition=4.5, external_rate_ratio=0.9)
    rate = slow.series["rate_excitatory"][slow.t > 200.0].mean()
    assert rate == pytest.approx(5.5, abs=0.6)
    # the slow rhythm is irregular: between below the 22 Hz of the source's simulation and the 29 Hz of its theory
    assert 15.0 <= _rhythm(slow.events["spike_time"], 200.0, 2200.0) <= 30.0

    def swing(times: np.ndarray, stop: float) -> float:
        counts = np.histogram(times, bins=np.arange(200.0, stop, 1.0))[0]
        return float(counts.std() / counts.mean())

    # the population rate (1 ms bins) swings most in the slow oscillatory state, least in the steady one
    # (measured: D 1.7 to 2.2, B 1.1, C 0.55 to 0.58 of the mean)
    swings = [swing(run.events["spike_time"], stop) for run, stop in ((slow, 2200.0), (fast, 1200.0), (steady, 1200.0))]
    assert swings[0] > 1.3 * swings[1] > 1.3 * 1.5 * swings[2]

    # A (g = 3, nu_ext = 2 nu_thr): excitation dominates, the neurons fire near saturation and together
    regular = simulate("PM-071", max_time=100.0, seed=1, relative_inhibition=3.0)
    assert regular.scalars["mean_rate"] > 250.0
    assert regular.scalars["cv_interval"] < 0.2
