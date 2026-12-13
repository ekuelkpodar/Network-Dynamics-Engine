"""The network of spiking neurons of Izhikevich (PM-121) against its source:
E. M. Izhikevich, 'Simple model of spiking neurons', IEEE Trans. Neural
Networks 14, 1569-1572 (2003).

Checked: the first steps of one neuron computed by hand from Eqs. 1-3 and the
step lengths of the printed program; a transcription of the printed program,
written here independently of the engine, spike for spike; the resting
potential and the onset of repetitive firing from the algebra of Eqs. 1-2;
the firing patterns Section III attributes to the cell types; the mean firing
rate of 'around 8 Hz' and the slow rhythm of Section IV / Fig. 3.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from unde import analytic, simulate
from unde.engines.rng import derive_seeds

ONE = {"n_excitatory": 1, "n_inhibitory": 0, "excitatory_input": 0.0, "heterogeneity": 0.0}


def _spikes(max_time: float = 400.0, **params: Any) -> NDArray[np.float64]:
    return np.asarray(simulate("PM-121", max_time=max_time, **ONE, **params).events["spike_time"])


def test_first_steps_of_one_neuron_by_hand() -> None:
    """One regular spiking neuron (a, b, c, d = 0.02, 0.2, -65, 8) with I = 10,
    from v = -65, u = b v = -13.

    Step 1: 0.04 * 65^2 - 5 * 65 + 140 + 13 + 10 = 169 - 325 + 163 = 7, so
    v = -65 + 0.5 * 7 = -61.5; then 0.04 * 61.5^2 = 151.29 and
    151.29 - 307.5 + 163 = 6.79, so v = -61.5 + 3.395 = -58.105;
    u = -13 + 0.02 * (0.2 * -58.105 + 13) = -13 + 0.02 * 1.379 = -12.97242.
    """
    run = simulate("PM-121", max_time=200.0, constant_input=10.0, **ONE)  # one row per millisecond
    v = run.series["mean_potential"]
    assert v[0] == -65.0
    assert v[1] == pytest.approx(-58.105, abs=1e-12)
    # step 2, with the same arithmetic done by the machine
    v1, u1 = -58.105, -12.97242
    half = v1 + 0.5 * (0.04 * v1 * v1 + 5 * v1 + 140 - u1 + 10)
    v2 = half + 0.5 * (0.04 * half * half + 5 * half + 140 - u1 + 10)
    assert v[2] == pytest.approx(v2, abs=1e-10)
    # a short run: the state after exactly one step
    once = simulate("PM-121", max_time=1.0, constant_input=10.0, **ONE)
    assert once.events["potential"][0] == pytest.approx(-58.105, abs=1e-12)
    assert once.events["recovery"][0] == pytest.approx(-12.97242, abs=1e-12)


def _printed_program(ne: int, ni: int, steps: int, seed: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The program of Section IV, statement by statement, with element-by-element
    loops in place of its vector operations.  The random numbers are drawn in
    the program's order from NumPy's default generator, seeded with the seed
    the engine gives the first realisation of an experiment."""
    rng = np.random.default_rng(int(derive_seeds(seed, 1)[0]))
    re, ri = rng.random(ne), rng.random(ni)
    n = ne + ni
    a = [0.02] * ne + [0.02 + 0.08 * x for x in ri]
    b = [0.2] * ne + [0.25 - 0.05 * x for x in ri]
    c = [-65 + 15 * x ** 2 for x in re] + [-65.0] * ni
    d = [8 - 6 * x ** 2 for x in re] + [2.0] * ni
    s_e, s_i = 0.5 * rng.random((n, ne)), -rng.random((n, ni))
    s = [[float(s_e[i, j]) if j < ne else float(s_i[i, j - ne]) for j in range(n)] for i in range(n)]
    v = [-65.0] * n
    u = [b[i] * v[i] for i in range(n)]
    times: list[int] = []
    who: list[int] = []
    for t in range(1, steps + 1):
        noise = rng.standard_normal(n)
        current = [(5.0 if i < ne else 2.0) * float(noise[i]) for i in range(n)]
        fired = [i for i in range(n) if v[i] >= 30]
        times += [t] * len(fired)
        who += fired
        for j in fired:
            v[j] = c[j]
            u[j] = u[j] + d[j]
        for i in range(n):
            current[i] += sum(s[i][j] for j in fired)
        for i in range(n):
            v[i] = v[i] + 0.5 * (0.04 * v[i] ** 2 + 5 * v[i] + 140 - u[i] + current[i])
            v[i] = v[i] + 0.5 * (0.04 * v[i] ** 2 + 5 * v[i] + 140 - u[i] + current[i])
            u[i] = u[i] + a[i] * (b[i] * v[i] - u[i])
    return np.asarray(times, np.int64), np.asarray(who, np.int64)


@pytest.mark.parametrize(("ne", "ni", "steps", "seed"), [(80, 20, 400, 3), (160, 40, 200, 11)])
def test_engine_repeats_a_transcription_of_the_printed_program(ne: int, ni: int, steps: int, seed: int) -> None:
    """Same spikes, same neurons, same milliseconds.  (Sums over the neurons that
    fired are added in another order by the engine, so a potential can differ
    in its last digits; the test would fail if that ever moved a spike.)"""
    times, who = _printed_program(ne, ni, steps, seed)
    run = simulate("PM-121", max_time=float(steps), seed=seed, n_excitatory=ne, n_inhibitory=ni)
    assert times.size > 100
    assert np.array_equal(run.events["spike_time"], times)
    assert np.array_equal(run.events["spike_neuron"], who)
    assert run.scalars["spikes"] == times.size
    assert np.array_equal(run.events["spikes"], np.bincount(who, minlength=ne + ni))
    assert run.scalars["mean_rate_excitatory"] == pytest.approx(1000.0 * np.count_nonzero(who < ne) / (ne * steps))


def test_resting_potential_and_onset_of_firing() -> None:
    """Without input a neuron rests where both right-hand sides vanish: -70 mV
    for b = 0.2 ('between -70 and -60 mV depending on the value of b', Section
    II).  For b > a the resting state loses its stability (Andronov-Hopf, as
    Section II says for b > a) at I = 3.7975 for a = 0.02, b = 0.2."""
    assert analytic.izhikevich_rest_potential(0.2) == pytest.approx(-70.0, abs=1e-9)
    assert -70.0 < analytic.izhikevich_rest_potential(0.25) < -60.0
    assert analytic.izhikevich_threshold_current(0.02, 0.2) == pytest.approx(3.7975, abs=1e-9)
    assert analytic.izhikevich_threshold_current(0.3, 0.2) == pytest.approx(4.0, abs=1e-9)  # b < a: saddle-node
    for b, current in ((0.2, 0.0), (0.25, 0.0), (0.2, 2.0), (0.2, 3.5)):
        run = simulate("PM-121", max_time=3000.0, b_excitatory=b, constant_input=current, **ONE)
        rest = analytic.izhikevich_rest_potential(b, current)
        assert run.events["potential"][0] == pytest.approx(rest, abs=1e-6)
        assert run.events["recovery"][0] == pytest.approx(b * rest, abs=1e-6)
        assert run.events["spikes"][0] <= 1  # at most one spike while settling from -65 mV
    # below the onset the neuron is silent in the long run, above it it keeps firing
    below, above = _spikes(4000.0, constant_input=3.7), _spikes(4000.0, constant_input=3.9)
    assert below.size <= 1
    assert above.size > 20 and 4000.0 - above.max() < 1.5 * np.diff(above).max()  # still firing at the end
    with pytest.raises(ValueError, match="no resting state"):
        analytic.izhikevich_rest_potential(0.2, 4.5)


def test_cell_types_of_section_iii() -> None:
    """What Section III says of the cell types, for a step of current I = 10 as
    in Fig. 2, at the program's resolution of 1 ms (Fig. 2 itself used 0.1 ms,
    so spike times are not compared)."""
    regular = np.diff(_spikes(constant_input=10.0))
    # RS: 'a few spikes with short interspike period and then the period increases'
    assert regular[0] < 0.7 * regular[1:].min()
    # IB (c = -55, d = 4): 'a stereotypical burst of spikes followed by repetitive single spikes'
    bursting = np.diff(_spikes(constant_input=10.0, c_excitatory=-55.0, d_excitatory=4.0))
    assert bursting[0] <= 5 and bursting[1:].min() >= 30
    # CH (c = -50, d = 2): 'stereotypical bursts of closely spaced spikes'; inter-burst
    # frequency 'as high as 40 Hz'
    chattering = np.diff(_spikes(constant_input=10.0, c_excitatory=-50.0, d_excitatory=2.0))
    within, between = chattering[chattering <= 5], chattering[chattering > 5]
    assert within.size >= 2 * between.size > 0
    assert between.min() >= 25  # bursts recur at no more than 40 Hz
    assert np.ptp(between) <= 2  # stereotypical
    # FS (a = 0.1; d = 2 as for the inhibitory cells): 'extremely high frequency'
    fast = _spikes(constant_input=10.0, a_excitatory=0.1, d_excitatory=2.0)
    assert fast.size >= 3 * (regular.size + 1)
    # stronger current, higher frequency (RS)
    assert _spikes(constant_input=20.0).size > regular.size + 1


def test_network_fires_at_about_8_hz_with_an_alpha_rhythm() -> None:
    """Section IV: 'mean firing rates around 8 Hz' and 'episodes of synchronized
    firings in the alpha ... frequency range (10 ... Hz)' for the program's
    network of 1000 neurons run for 1000 ms.

    Measured over 20 seeds: mean rate 7.56 Hz (7.20 to 7.83 over the seeds);
    the strongest line of the spectrum of the population activity at 7 or 8 Hz
    in 18 of 20 runs.  The source's 'around 8' is read as 8 +- 1 Hz, and the
    alpha range as 5 to 15 Hz.
    """
    rates, peaks = [], []
    for seed in range(8):
        run = simulate("PM-121", max_time=1000.0, seed=seed)
        rates.append(run.scalars["mean_rate"])
        per_ms = np.bincount(run.events["spike_time"].astype(np.int64), minlength=1001)[1:]
        power = np.abs(np.fft.rfft(per_ms - per_ms.mean())) ** 2  # lines 1 Hz apart
        peaks.append(2 + int(np.argmax(power[2:])))
        assert run.scalars["spikes"] == run.events["spike_time"].size
        # the rows of the output hold the same spikes: 5 ms each, rates in Hz
        counted = (800 * run.series["rate_excitatory"] + 200 * run.series["rate_inhibitory"]) * 0.005
        assert counted.sum() == pytest.approx(run.scalars["spikes"])
    assert abs(np.mean(rates) - 8.0) < 1.0
    assert all(abs(r - 8.0) < 1.0 for r in rates)
    assert np.median(peaks) == pytest.approx(10.0, abs=5.0)
    assert sum(5 <= p <= 15 for p in peaks) >= 6
