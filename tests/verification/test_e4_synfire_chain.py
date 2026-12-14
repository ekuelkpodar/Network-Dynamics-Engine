"""Verification of the synfire chain (PM-240) against Diesmann, Gewaltig and
Aertsen, 'Stable propagation of synchronous spiking in cortical neural
networks', Nature 402, 529 (1999).

Exact checks use the closed form of the postsynaptic potential (the response of
a leaky membrane to an alpha-function current) and Campbell's theorem; the
statistical checks stay well away from the borders the source draws, because
the engine's neuron has no relative refractoriness and those borders sit a
little elsewhere (see the spec's notes).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from unde import analytic, simulate

TAU, TO_PEAK, AMPLITUDE = 10.0, 1.7, 0.14          # Methods, 'Model neuron'
TAU_A = analytic.alpha_psp_time_constant(TAU, TO_PEAK)
QUIET: dict[str, Any] = {"excitatory_synapses": 0, "inhibitory_synapses": 0, "warm_up": 0.0}


def _psp(t: Any) -> np.ndarray:
    """One postsynaptic potential of height 0.14 mV, a time t after the spike."""
    return AMPLITUDE * analytic.alpha_psp(t, TAU, TAU_A) / analytic.alpha_psp_peak(TAU, TAU_A)[1]


def test_alpha_psp_solves_the_membrane_equation() -> None:
    """The closed form against a direct numerical solution of tau dV/dt = -V + i(t)."""
    from scipy.integrate import solve_ivp
    for tau, tau_a in ((10.0, TAU_A), (4.0, 1.5), (2.0, 7.0)):
        sol = solve_ivp(lambda t, v, tau, tau_a: (-v + (t / tau_a) * math.exp(1.0 - t / tau_a)) / tau,
                        (0.0, 40.0), [0.0], args=(tau, tau_a), rtol=1e-11, atol=1e-13, dense_output=True)
        times = np.linspace(0.0, 40.0, 81)
        assert np.allclose(sol.sol(times)[0], analytic.alpha_psp(times, tau, tau_a), rtol=1e-8, atol=1e-11)
        t_peak, peak = analytic.alpha_psp_peak(tau, tau_a)
        near = analytic.alpha_psp(t_peak + np.array([-1e-4, 1e-4]), tau, tau_a)
        assert np.all(near < peak)
        if tau_a < tau:      # the inverse is for a current faster than the membrane
            assert analytic.alpha_psp_time_constant(tau, t_peak) == pytest.approx(tau_a, rel=1e-9)


def test_single_spike_gives_the_published_psp() -> None:
    """One spike into one neuron without background: the potential follows the
    closed form, peaks 0.14 mV above rest 1.7 ms after the spike and stays
    above half that for 8.5 ms (the three numbers of the Methods; the
    half-width is not an input)."""
    run = simulate("PM-240", max_time=40.0, group_size=1, groups=1, packet_spikes=1, **QUIET)
    v = run.series["mean_potential"] + 70.0
    assert np.allclose(v, _psp(run.t - 10.0), rtol=0, atol=1e-12)
    fine = simulate("PM-240", max_time=20.0, group_size=1, groups=1, packet_spikes=1, **QUIET)
    v_fine = fine.series["mean_potential"] + 70.0
    k = int(np.argmax(v_fine))
    assert fine.t[k] == pytest.approx(11.7) and v_fine[k] == pytest.approx(0.14, rel=1e-12)
    assert analytic.alpha_psp_peak(TAU, TAU_A)[0] == pytest.approx(1.7, rel=1e-10)
    half_width = analytic.alpha_psp_half_width(TAU, TAU_A)
    assert round(half_width, 1) == 8.5
    above = run.t[v >= 0.07]
    assert above[-1] - above[0] == pytest.approx(half_width, abs=0.4)   # rows are 0.2 ms apart
    assert run.scalars["firing_rate"] == 0.0


def test_subthreshold_response_is_the_exact_sum_of_psps() -> None:
    """A spread-out packet too small to make anyone fire: every neuron of the
    first group carries the sum of one potential per packet spike, the second
    group nothing."""
    # 200 rows over 40 ms: every recorded time is a multiple of the time step
    run = simulate("PM-240", max_time=40.0, seed=4, group_size=3, groups=2, packet_spikes=40,
                   packet_dispersion=2.0, packet_time=12.0, **QUIET)
    packet = run.events["packet_time"]
    assert packet.size == 40 and 0.5 < packet.std() < 4.0 and np.allclose(packet * 10, np.round(packet * 10))
    want = _psp(run.t[:, None] - packet[None, :]).sum(axis=1)
    assert want.max() < 15.0 and want.max() > 3.0
    # the mean is over both groups: the second stays at rest
    assert np.allclose(run.series["mean_potential"] + 70.0, 0.5 * want, rtol=0, atol=1e-11)
    final = run.events["potential"] + 70.0
    assert np.allclose(final[:3], want[-1], rtol=0, atol=1e-11) and np.all(final[3:] == 0.0)
    assert run.events["spike_time"].size == 0


def test_background_fluctuations_follow_campbells_theorem() -> None:
    """Neurons that cannot fire (threshold out of reach) under the background
    input of the Methods: mean and standard deviation of the potential are
    (r_e - r_i) int V dt and sqrt((r_e + r_i) int V^2 dt).  The standard
    deviation is the 2.85 mV of the source; the source's mean, 8.25 mV, is
    1.8% below the value its own numbers give and is not asserted."""
    rate_e, rate_i = 17600 * 2.0 / 1000.0, 2400 * 12.5 / 1000.0          # spikes per ms
    mean, sd = analytic.shot_noise_mean_sd(AMPLITUDE, TAU, TAU_A, rate_e, rate_i)
    assert round(sd, 2) == 2.85
    assert mean == pytest.approx(8.4018, abs=1e-3)
    samples = []
    for seed in range(5):
        run = simulate("PM-240", max_time=100.0, seed=seed, group_size=2000, groups=1, packet_spikes=0,
                       threshold=1000.0)
        assert run.events["spike_time"].size == 0
        samples.append(run.events["potential"] + 70.0)
    v = np.concatenate(samples)                    # 10,000 independent neurons
    # standard errors: sd / sqrt(N) = 0.028 for the mean, about sd / sqrt(2 N) = 0.020 for the sd
    assert abs(v.mean() - mean) < 4 * sd / math.sqrt(v.size)
    assert abs(v.std() - sd) < 4 * sd / math.sqrt(2 * v.size)


def test_volley_of_one_group_without_noise_is_exact() -> None:
    """Without background every neuron is the same and the chain is exact
    arithmetic: a synchronous packet of a spikes lifts a neuron to 0.14 a mV at
    most, so 107 spikes (14.98 mV) fire nobody and 108 (15.12 mV) fire the
    whole group, at the first grid time at which a PSPs reach 15 mV; the next
    group then receives one spike per neuron of the group, a delay later."""
    grid = 0.1 * np.arange(1, 400)

    def latency(spikes: int) -> float:
        return float(grid[np.flatnonzero(spikes * _psp(grid) >= 15.0)[0]])

    silent = simulate("PM-240", max_time=60.0, group_size=120, groups=3, packet_spikes=107, **QUIET)
    assert silent.events["spike_time"].size == 0 and silent.scalars["propagated"] == 0.0
    run = simulate("PM-240", max_time=60.0, group_size=120, groups=3, packet_spikes=108, **QUIET)
    times, group = run.events["spike_time"], run.events["spike_group"]
    first = 10.0 + latency(108)
    assert latency(108) > latency(120) > 0.5       # 108 spikes barely reach the threshold, 120 do so earlier
    for g, when in ((1, first), (2, first + 5.0 + latency(120)), (3, first + 2 * (5.0 + latency(120)))):
        mine = times[group == g]
        earliest = mine[mine < when + 0.5]
        assert earliest.size == 120 and np.allclose(earliest, when, rtol=0, atol=1e-9)
    assert np.allclose(run.events["volley_spikes"][:1], 120) and run.scalars["propagated"] == 1.0
    assert np.allclose(run.events["volley_time"], [first, first + 5.0 + latency(120),
                                                   first + 2 * (5.0 + latency(120))], rtol=0, atol=1e-9)
    # a neuron is held for the refractory time: no second spike within 1 ms of the first
    neuron = run.events["spike_neuron"]
    for i in range(0, 360, 60):
        own = np.sort(times[neuron == i])
        assert np.all(np.diff(own) > 1.0 - 1e-9)


def test_strong_packet_travels_and_weak_packet_dies() -> None:
    """The source's central statement for groups of 100 neurons: a synchronous
    packet with enough spikes travels down the chain, one with too few dies
    out, and groups that are too small carry nothing.  The source puts the
    borders at about 49 spikes and 89 neurons; the checks use 70 and 25 spikes
    and groups of 60, far from them on either side."""
    strong = [simulate("PM-240", max_time=90.0, seed=s, packet_spikes=70) for s in range(10)]
    assert all(r.scalars["propagated"] == 1.0 for r in strong)
    assert all(r.series["front_group"][-1] == 10.0 for r in strong)
    assert all(r.scalars["last_volley_spikes"] >= 90 for r in strong)
    weak = [simulate("PM-240", max_time=90.0, seed=s, packet_spikes=25) for s in range(10)]
    assert all(r.scalars["propagated"] == 0.0 for r in weak)
    assert all(r.scalars["last_volley_spikes"] <= 10 for r in weak)
    small = [simulate("PM-240", max_time=90.0, seed=s, group_size=60, packet_spikes=60) for s in range(10)]
    assert all(r.scalars["propagated"] == 0.0 for r in small)
    # spread-out but full packets survive too (the source's 'many, weakly synchronized spikes')
    wide = [simulate("PM-240", max_time=90.0, seed=s, packet_spikes=90, packet_dispersion=2.5) for s in range(10)]
    assert all(r.scalars["propagated"] == 1.0 for r in wide)


def test_stable_volley_has_submillisecond_dispersion() -> None:
    """Whatever the surviving packet, the volley settles on the same state
    (the source's attractor) with a dispersion well below a millisecond and
    essentially all its spikes within +-1 ms.  The source gives 0.5 ms and
    about 95 spikes; this neuron settles near 0.2-0.3 ms and 100 spikes, so
    only 'the same state' and 'sub-millisecond' are asserted."""
    ends = []
    for kwargs in ({"packet_spikes": 60}, {"packet_spikes": 100, "packet_dispersion": 2.0}):
        for seed in range(8):
            run = simulate("PM-240", max_time=90.0, seed=seed, **kwargs)
            assert run.scalars["propagated"] == 1.0
            times = run.events["spike_time"][run.events["spike_group"] == 10]
            centre = run.events["volley_time"][-1]
            volley = times[np.abs(times - centre) <= 5.0]
            ends.append((run.scalars["last_volley_spikes"], run.scalars["last_volley_dispersion"],
                         np.mean(np.abs(volley - centre) <= 1.0)))
    spikes, dispersion, within = (np.array(x) for x in zip(*ends, strict=True))
    assert np.all(dispersion < 0.6) and np.all(dispersion > 0.05)
    assert np.all(within > 0.9)
    # the two kinds of packet end in the same state
    assert abs(spikes[:8].mean() - spikes[8:].mean()) < 3.0
    assert abs(dispersion[:8].mean() - dispersion[8:].mean()) < 0.1


def test_work_ceiling_ends_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run that would need more than the ceiling of work stops with the reason
    size-limit, at the last step the ceiling allows."""
    from unde.engines import e4_circuits
    monkeypatch.setattr(e4_circuits, "MAX_WORK", 1_000_000)
    run = simulate("PM-240", max_time=1e9, group_size=10, groups=2, packet_spikes=0)
    assert run.stop_reason == "size-limit"
    per_step = 20 + e4_circuits.STEP_COST
    assert run.t[-1] == pytest.approx(0.1 * (1_000_000 // per_step - 500))
    with pytest.raises(ValueError, match="warm_up alone exceeds"):
        simulate("PM-240", max_time=10.0, group_size=10, groups=2, warm_up=1e6)
    # neurons that fire at every step (threshold below the mean potential, no refractory time)
    monkeypatch.setattr(e4_circuits, "MAX_SPIKES", 20_000)
    busy = simulate("PM-240", max_time=100.0, group_size=100, groups=2, packet_spikes=0, refractory=0.0,
                    threshold=-69.0)
    assert busy.stop_reason == "size-limit" and busy.t[-1] < 100.0
    assert 20_000 < busy.events["spike_time"].size < 40_000
