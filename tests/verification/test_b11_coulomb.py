"""PM-342, Coulomb stress transfer.

Checked against R. S. Stein, 'The role of stress transfer in earthquake
occurrence', Nature 402 (1999) 605: Eq. 1 with stress triggers and
shadows, Dieterich's rate equation (Eq. 2) for small shocks after a
stress step, the time advance of a stressed fault, and the clustering of
ruptures along a chain of faults.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad

from unde import simulate
from unde.analytic_coulomb import (
    coulomb_change,
    dieterich_mean_rate,
    dieterich_rate,
    fault_stress,
    resolved_coulomb,
    time_advance,
)
from unde.engines.e7_coulomb import expected_shocks, gamma_after
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-342")


def test_slip_raises_stress_off_the_tips_and_shadows_the_sides() -> None:
    """A 20-km fault slipping 2 m (30-bar drop) raises the stress beyond its tips and
    lowers it alongside; off-fault changes are a few bars a fault length away and fall
    off as 1/r^2; unclamping adds mu' Delta sigma_n (Eq. 1)."""
    ahead = resolved_coulomb(*fault_stress(30.0, 0.0, 10.0, 2.0), 0.0, 0.4)
    beside = resolved_coulomb(*fault_stress(0.0, 5.0, 10.0, 2.0), 0.0, 0.4)
    assert 1.0 < ahead < 5.0 and beside < 0
    far = [float(resolved_coulomb(*fault_stress(r, 0.0, 10.0, 2.0), 0.0, 0.4))
           for r in (100.0, 200.0)]
    assert math.isclose(far[0] / far[1], 4.0, rel_tol=0.05)
    # the two sides of the fault see the same shear and opposite normal stress
    up, down = fault_stress(15.0, 5.0, 10.0, 2.0), fault_stress(15.0, -5.0, 10.0, 2.0)
    assert math.isclose(up[2], down[2]) and math.isclose(up[0], -down[0])
    assert coulomb_change(1.0, 2.0, 0.4) == 1.8 and coulomb_change(1.0, 2.0, 0.4, -2.0) == 1.0
    s = fault_stress(15.0, 5.0, 10.0, 2.0)
    assert resolved_coulomb(*s, 0.5, 0.8) != resolved_coulomb(*s, 0.5, 0.0)
    run = simulate(MODEL, None, {"duration": 1.0}, seed=3)
    # roughly as many faults are brought closer to failure as are shadowed
    assert 0.35 < run.scalars["share_of_transfers_positive"] < 0.65
    assert run.scalars["largest_transfer"] < 30.0


def test_small_shocks_follow_dieterichs_rate_equation() -> None:
    """After a step Delta sigma_f the rate jumps by exp(Delta sigma_f / A sigma_n) and
    recovers over t_a (Eq. 2); a drop gives antishocks. The engine's integrated rates
    match Eq. 2, and after a mainshock the small shocks on each fault follow it."""
    a_sigma, rate = 0.4343, 0.1
    ta = a_sigma / rate
    for step in (-1.0, 0.3, 1.0, 2.0):
        gamma = np.array([1.0 / rate * math.exp(-step / a_sigma)])
        numeric = quad(lambda t, s=step: float(dieterich_rate(t, s, a_sigma, ta)), 0.0, 20.0,
                       points=[0.01, 0.1, 1.0], limit=200)[0]
        assert math.isclose(float(expected_shocks(gamma, 20.0, rate, a_sigma, 1.0)[0]), numeric,
                            rel_tol=1e-4)
        assert math.isclose(numeric / 20.0, dieterich_mean_rate(step, a_sigma, ta, 20.0),
                            rel_tol=1e-4)
        later = gamma_after(gamma, 3.0, rate, a_sigma)
        assert math.isclose(1.0 / (rate * later[0]), float(dieterich_rate(3.0, step, a_sigma, ta)))
    assert math.isclose(float(dieterich_rate(0.0, 1.0, a_sigma, ta)), 10.0, rel_tol=1e-3)
    observed, predicted = {1: 0.0, -1: 0.0}, {1: 0.0, -1: 0.0}
    for seed in range(4):
        run = simulate(MODEL, None, {"duration": 5.0, "faults": 40}, seed=seed,
                       variant="mainshock")
        assert run.scalars["ruptures"] == 1
        k = np.asarray(run.scalars["transfers_from_fault_0"])
        shocks = run.node["small_shocks"]
        for j in range(1, len(k)):
            side = 1 if k[j] > 0 else -1
            observed[side] += shocks[j]
            predicted[side] += 10.0 * 5.0 * dieterich_mean_rate(k[j], a_sigma, ta, 5.0)
    for side in (1, -1):
        assert abs(observed[side] / predicted[side] - 1.0) < 0.08, (observed, predicted)
    # rates rise where stress rose and fall in the shadows (antishocks)
    assert observed[1] / predicted[1] > 0 and predicted[1] > predicted[-1]


def test_a_stress_step_advances_the_next_rupture() -> None:
    """'Time advance': a fault given Delta sigma_f ruptures Delta sigma_f / stressing
    rate earlier; 1 bar at 0.1 bar/yr is ten years."""
    assert math.isclose(time_advance(1.0, 0.1), 10.0)
    for seed in range(5):
        params = {"faults": 2, "duration": 400.0, "dt": 0.5}
        coupled = simulate(MODEL, None, params, seed=seed, variant="mainshock").scalars
        alone = simulate(MODEL, None, {**params, "coupling": 0.0}, seed=seed,
                         variant="mainshock").scalars
        k01 = coupled["transfers_from_fault_0"][1]
        shift = alone["first_rupture_times"][1] - coupled["first_rupture_times"][1]
        assert math.isclose(shift, time_advance(k01, 0.1), abs_tol=1e-6), (shift, k01)


def test_ruptures_cluster_along_a_chain_of_faults() -> None:
    """Faults end to end load their neighbours: a rupture is followed by one on an
    adjacent fault far more often than independent faults would give (the falling
    dominoes of the North Anatolian fault)."""
    def follow_rate(coupling: float) -> float:
        hits = total = 0
        for seed in range(6):
            s = simulate(MODEL, None, {"faults": 10, "coupling": coupling, "duration": 3000.0},
                         seed=seed, variant="chain").scalars
            times, seq = np.asarray(s["rupture_times"]), np.asarray(s["rupture_sequence"])
            for e, (t, i) in enumerate(zip(times, seq, strict=True)):
                # ruptures later in the record, the same cascade included
                later = (np.arange(len(seq)) > e) & (times <= t + 30.0) & (np.abs(seq - i) == 1)
                hits += bool(later.any())
                total += 1
        return hits / total

    coupled, independent = follow_rate(1.0), follow_rate(0.0)
    assert coupled > 1.5 * independent, (coupled, independent)
