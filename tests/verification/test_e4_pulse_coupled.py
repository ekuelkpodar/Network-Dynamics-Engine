"""The pulse-coupled oscillators (PM-062) against their source: R. E. Mirollo
and S. H. Strogatz, 'Synchronization of pulse-coupled biological oscillators',
SIAM J. Appl. Math. 50, 1645-1662 (1990).

Checked: two oscillators against the firing map of Eq. 2.1, computed here by
hand; the return map and the repelling fixed point of the solvable curve
(Eqs. 2.10, 2.17); a direct integration of Peskin's equation (Eq. 1.1) with
the pulse rule (Eq. 1.2), written here in the state x and not in the phase;
the main theorem and the monotone growth of the groups for the simulation of
Section 3.4; the cases without pulses and with pulses that absorb at once.

Not asserted: the time to synchrony of the source's Fig. 5 (about 9 cycles).
With the printed pulse of 0.3 for 100 oscillators the runs synchronize within
0.1 to 0.6 cycles (40 seeds); see REGISTRY_ISSUES 20.B.1.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from unde import analytic, simulate

LOG = {"rise": "logarithmic", "oscillators": 2}


def _f(phi: float, b: float) -> float:
    return math.log(1.0 + (math.exp(b) - 1.0) * phi) / b


def _g(x: float, b: float) -> float:
    return (math.exp(b * x) - 1.0) / (math.exp(b) - 1.0)


def test_two_oscillators_follow_the_firing_map() -> None:
    """Oscillator A at x = 0 (it has just fired), B at the phase 0.6, b = 2, eps = 0.1.

    B fires after 1 - 0.6 = 0.4.  A is then at the phase 0.4, x = f(0.4) =
    ln(1 + 0.4 (e^2 - 1)) / 2 = ln(3.5556224) / 2 = 0.6342650; the pulse makes it
    0.7342650, the phase g(0.7342650) = (e^1.4685300 - 1) / (e^2 - 1) =
    3.3428435 / 6.3890561 = 0.5232145 (Eq. 2.1).  A fires after another
    1 - 0.5232145 = 0.4767855, at t = 0.8767855.
    """
    b, eps, phi = 2.0, 0.1, 0.6
    h1 = _g(eps + _f(1.0 - phi, b), b)
    assert h1 == pytest.approx(0.5232145, abs=2e-7)
    assert analytic.pulse_coupled_firing_map(phi, eps, b) == pytest.approx(h1, abs=1e-14)
    start = [0.0, _f(phi, b)]
    # just after the first firing: B at 0, A at h(phi), both moved on by 0.1
    run = simulate("PM-062", initial=start, max_time=0.5, dissipation=b, pulse=eps, **LOG)
    assert run.events["phase"] == pytest.approx([h1 + 0.1, 0.1], abs=1e-12)
    assert run.scalars["firings"] == 1 and run.scalars["synchronized"] == 0
    # after the second firing, at t = 0.4 + (1 - h1): A at 0, B at h(h(phi))
    h2 = _g(eps + _f(1.0 - h1, b), b)
    run = simulate("PM-062", initial=start, max_time=0.4 + (1.0 - h1) + 0.05, dissipation=b, pulse=eps, **LOG)
    assert run.events["phase"] == pytest.approx([0.05, h2 + 0.05], abs=1e-12)
    assert run.scalars["firings"] == 2
    # the state of an oscillator is f of its phase
    assert run.events["state"] == pytest.approx([_f(0.05, b), _f(h2 + 0.05, b)], abs=1e-12)


@pytest.mark.parametrize(("b", "eps"), [(1.0, 0.25), (3.0, 0.1), (10.0, 0.05)])
def test_return_map_and_fixed_point_of_the_solvable_curve(b: float, eps: float) -> None:
    """Eq. 2.17: phi* = (e^{b(1+eps)} - 1) / ((e^b - 1)(e^{b eps} + 1)); Eq. 2.10:
    R(phi) = lambda^2 (phi - phi*) + phi* with lambda = e^{b eps}."""
    star = analytic.pulse_coupled_fixed_point(b, eps)
    assert star == pytest.approx((math.exp(b * (1 + eps)) - 1) / ((math.exp(b) - 1) * (math.exp(b * eps) + 1)))
    # the fixed point solves eps = f(phi*) - f(1 - phi*) (the text above Eq. 2.17)
    assert _f(star, b) - _f(1.0 - star, b) == pytest.approx(eps, abs=1e-12)
    assert analytic.pulse_coupled_firing_map(star, eps, b) == pytest.approx(star, abs=1e-12)
    lam2 = math.exp(2.0 * b * eps)
    for offset in (-0.01, 0.004):
        phi = star + offset
        h1 = analytic.pulse_coupled_firing_map(phi, eps, b)
        t2 = (1.0 - phi) + (1.0 - h1)  # the second firing: the system is back in its first arrangement
        run = simulate("PM-062", initial=[0.0, _f(phi, b)], max_time=t2 + 0.01, dissipation=b, pulse=eps, **LOG)
        returned = run.events["phase"][1] - 0.01
        assert returned == pytest.approx(lam2 * offset + star, abs=1e-10)
    # started exactly at the fixed point, the two stay apart for many cycles; next to it they merge
    held = simulate("PM-062", initial=[0.0, _f(star, b)], max_time=5.0, dissipation=b, pulse=eps, **LOG)
    assert held.scalars["synchronized"] == 0 and held.series["groups"][-1] == 2
    for offset in (-0.02, 0.02):
        merged = simulate("PM-062", initial=[0.0, _f(star + offset, b)], max_time=200.0, dissipation=b,
                          pulse=eps, **LOG)
        assert merged.scalars["synchronized"] == 1 and merged.series["groups"][-1] == 1
        # the distance grows by lambda^2 per return (two firings, less than two cycles), Eq. 2.16
        returns = math.log(1.0 / 0.02) / (2.0 * b * eps)
        assert merged.scalars["synchronized_at"] <= 2.0 * (returns + 2.0)


def _direct(x0: list[float], drive: float, leak: float, eps: float, t_end: float) -> tuple[list[float], list[int], np.ndarray]:
    """Eq. 1.1 solved in the state x between firings, Eq. 1.2 at a firing, with
    the conventions of Section 3.4.  Returns the firing times, the number of
    oscillators firing at each, and the states at ``t_end``."""
    x = np.array(x0, float)
    top = drive / leak
    t, times, sizes = 0.0, [], []
    while True:
        # x(t + s) = top - (top - x) e^{-leak s} reaches 1 after s = ln((top - x) / (top - 1)) / leak
        wait = float(np.min(np.log((top - x) / (top - 1.0)))) / leak
        if t + wait > t_end:
            return times, sizes, top - (top - x) * math.exp(-leak * (t_end - t))
        x = top - (top - x) * math.exp(-leak * wait)
        t += wait
        firing = np.isclose(x, 1.0, rtol=0.0, atol=1e-12)
        x = np.where(firing, 0.0, x + firing.sum() * eps)
        x[x >= 1.0] = 0.0  # absorbed: they do not fire now and move with the group from here on
        times.append(t)
        sizes.append(int(firing.sum()))


@pytest.mark.parametrize(("n", "eps", "seed"), [(5, 0.05, 1), (12, 0.02, 2), (30, 0.004, 3)])
def test_engine_repeats_a_direct_integration_of_peskins_equation(n: int, eps: float, seed: int) -> None:
    drive, leak = 2.0, 1.0
    period = analytic.pulse_coupled_period(drive, leak)
    assert period == pytest.approx(math.log(2.0))  # x(t) = 2 (1 - e^{-t}) reaches 1 at ln 2
    x0 = list(np.random.default_rng(seed).random(n))
    cycles = 30
    t_end = cycles * period
    times, sizes, final = _direct(x0, drive, leak, eps, t_end)
    run = simulate("PM-062", initial=x0, max_time=t_end, oscillators=n, pulse=eps)
    assert run.scalars["period"] == pytest.approx(period)
    assert run.scalars["firings"] == len(times)
    assert run.series["fired"].sum() == sum(sizes)
    assert np.sort(run.events["state"]) == pytest.approx(np.sort(final), abs=1e-9)
    # the number of oscillators firing in each row of the output
    edges = run.t
    counted = np.histogram(times, bins=edges, weights=sizes)[0]
    # a firing within rounding of an edge may be counted on either side: leave those rows out
    close = np.abs(np.asarray(times)[:, None] - edges[None, :]).min(axis=0) < 1e-9
    clear = ~(close[:-1] | close[1:])
    assert clear.sum() > 150
    assert np.array_equal(run.series["fired"][1:][clear], counted[clear])
    # groups: equal states fire together
    assert run.series["groups"][-1] == np.unique(np.round(final, 9)).size


def test_population_synchronizes_as_in_section_3_4() -> None:
    """N = 100, S0 = 2, gamma = 1, eps = 0.3, uniform random states: the main
    theorem says that almost every start ends in synchrony, and Section 3.3 that
    groups never split."""
    period = math.log(2.0)
    spent = []
    for seed in range(20):
        run = simulate("PM-062", max_time=20 * period, seed=seed)
        groups = run.series["groups"]
        assert groups[0] == 100 and groups[-1] == 1 and np.all(np.diff(groups) <= 0)
        assert run.series["largest_group"][-1] == 1.0 and np.all(np.diff(run.series["largest_group"]) >= 0)
        assert run.scalars["synchronized"] == 1
        spent.append(run.scalars["synchronized_after_periods"])
        # in unison: all 100 fire once per cycle; a row is a tenth of a cycle (the bins of Fig. 5)
        late = run.series["fired"][-100:]
        assert set(late) == {0.0, 100.0} and late.sum() == 1000
        assert np.all(run.events["phase"] == run.events["phase"][0])
    assert max(spent) < 1.0  # see the module docstring: not the 9 cycles of Fig. 5
    # weaker pulses: slower, and still synchrony ('the time taken to synchronize is
    # inversely proportional to the product eps b', Section 2.5, for two oscillators)
    slow = [simulate("PM-062", max_time=60 * period, seed=seed, pulse=0.003) for seed in range(10)]
    assert all(run.scalars["synchronized"] == 1 for run in slow)
    assert min(run.scalars["synchronized_after_periods"] for run in slow) > 5 * max(spent)


def test_no_synchrony_without_pulses_and_absorption_at_strong_pulses() -> None:
    # eps = 0: 'convergence disappears when either the coupling or the dissipation is removed'
    free = simulate("PM-062", max_time=50.0, oscillators=20, pulse=0.0, seed=4)
    assert np.all(free.series["groups"] == 20) and free.scalars["synchronized"] == 0
    assert free.scalars["firings"] == pytest.approx(20 * 50.0 / math.log(2.0), abs=20)
    # a nearly straight curve (b close to 0): the return map is close to the identity
    flat = simulate("PM-062", initial=[0.0, 0.3], max_time=50.0, oscillators=2, rise="logarithmic",
                    dissipation=1e-6, pulse=0.01)
    assert flat.scalars["synchronized"] == 0
    # eps = 1: the first firing brings every other oscillator to the threshold (Eq. 1.2)
    once = simulate("PM-062", max_time=5.0, oscillators=50, pulse=1.0, seed=5)
    assert once.scalars["synchronized"] == 1 and once.series["groups"][1:].max() == 1
    first = (1.0 - float(np.max(analytic_phase_of_states(5, 50)))) * math.log(2.0)
    assert once.scalars["synchronized_at"] == pytest.approx(first, abs=1e-12)
    # absorbed oscillators do not fire at the moment of absorption (Section 3.4, convention 1):
    # two oscillators 0.05 apart in x, eps = 0.1: one firing, one oscillator
    pair = simulate("PM-062", initial=[0.90, 0.95], max_time=0.2, oscillators=2, pulse=0.1)
    assert pair.scalars["synchronized"] == 1 and pair.series["fired"].sum() == 1


def analytic_phase_of_states(seed: int, n: int) -> np.ndarray:
    """The phases of the engine's random start: states uniform on [0, 1] from the
    realisation's generator, phase = -ln(1 - x / 2) / ln 2 for S0 = 2, gamma = 1."""
    from unde.engines.rng import derive_seeds
    from unde.engines.stepped import generator

    x = generator(int(derive_seeds(seed, 1)[0])).random(n)
    return -np.log(1.0 - x / 2.0) / math.log(2.0)
