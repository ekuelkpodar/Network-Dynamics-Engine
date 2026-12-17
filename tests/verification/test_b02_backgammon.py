"""Verification of PM-473 Backgammon model (backgammon rule of engine E1).

Source: Ritort, 'Glassiness in a model without energy barriers', Phys. Rev.
Lett. 75, 1190 (1995), read as arXiv:cond-mat/9504081v2.
"""

from __future__ import annotations

import math

import numpy as np

from unde import analytic, simulate


def test_equilibrium_energy_matches_the_exact_statics() -> None:
    """Eq. (8): u = -2 e^(2 beta) / (y e^y), -2/e at infinite temperature;
    at moderate T the dynamics reaches it quickly, from a random start and
    from the ground state."""
    assert abs(analytic.backgammon_static_energy(math.inf) + 2 / math.e) < 1e-12
    assert analytic.backgammon_static_energy(1e-3) == -2.0
    for t in (0.3, 0.5, 1.0, 5.0):
        u = analytic.backgammon_static_energy(t)
        r = simulate("PM-473", seed=1, max_steps=1500, N=10_000, T=t)
        assert abs(r.events["energy"][500:].mean() - u) < 0.005
    g = simulate("PM-473", variant="from-ground-state", seed=1, max_steps=1500, N=10_000, T=0.5)
    assert abs(g.events["energy"][500:].mean() - analytic.backgammon_static_energy(0.5)) < 0.005


def test_time_to_the_ground_state_grows_exponentially() -> None:
    """At T = 0 the source finds <log tau> fitted by tau = 0.39 exp(0.67 N)
    sweeps for N from 5 to 20."""
    ns = (6, 8, 10, 12)
    logs = []
    for n in ns:
        taus = [simulate("PM-473", seed=s, max_steps=10**7, N=n, T=0.0).scalars["sweeps"]
                for s in range(150)]
        logs.append(float(np.mean(np.log(taus))))
    slope = np.polyfit(ns, logs, 1)[0]
    assert 0.58 < slope < 0.75
    for n, lg in zip(ns, logs, strict=True):
        assert abs(lg - math.log(analytic.backgammon_ground_time(n))) < 0.4


def test_energy_decay_at_zero_temperature_follows_eq_10() -> None:
    """Eq. (10): at T = 0 the time to bring the energy down to u grows like
    the integral of exp(2 / (2 + u)), far faster than any power. Here the
    measured times grow at nearly the rate of Eq. (10) over the last decade,
    but are several times longer than it (the equation has no fitted
    prefactor; see docs/REGISTRY_ISSUES.md 27.B.4)."""
    r = simulate("PM-473", seed=3, max_steps=10_000, N=20_000, T=0.0)
    e = r.events["energy"]
    assert np.all(np.diff(e) <= 0)
    u0 = e[0]
    pred = {t: analytic.backgammon_decay_time(u0, e[t - 1]) for t in (1000, 10_000)}
    growth = math.log(pred[10_000] / pred[1000]) / math.log(10.0)
    assert 0.75 < growth < 1.1
    assert 2.0 < 10_000 / pred[10_000] < 12.0


def test_low_temperature_relaxation_is_slow() -> None:
    """Fig. 1: below T of about 0.17 a run from a random start stays well
    above the static energy, while at T = 0.5 it has reached it."""
    cold = simulate("PM-473", seed=4, max_steps=2000, N=10_000, T=0.1)
    gap_cold = cold.events["energy"][-200:].mean() - analytic.backgammon_static_energy(0.1)
    warm = simulate("PM-473", seed=4, max_steps=2000, N=10_000, T=0.5)
    gap_warm = warm.events["energy"][-200:].mean() - analytic.backgammon_static_energy(0.5)
    assert gap_cold > 0.05 and abs(gap_warm) < 0.005
