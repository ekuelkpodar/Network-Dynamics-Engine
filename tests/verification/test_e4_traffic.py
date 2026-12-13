"""Verification of PM-199, the intelligent driver model (engine E4), against
Treiber, Hennecke and Helbing, Phys. Rev. E 62, 1805 (2000), arXiv:cond-mat/0002177v2:
an independent integration, closed forms that follow from the source's
equations, and values read from the source's text and Figs. 1-5.

Values read off printed curves are compared with the tolerance of the reading,
which is stated at each comparison.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from unde import analytic, simulate

V0, T, A, B, DELTA, S0, LENGTH = 120.0 / 3.6, 1.6, 0.73, 1.67, 4.0, 2.0, 5.0


def _reference_rhs(t: float, y: np.ndarray, n: int, road: float, p: dict[str, float]) -> np.ndarray:
    """Eqs. 6 and 7 written out vehicle by vehicle for a circular road."""
    out = np.empty(2 * n)
    for i in range(n):
        x, v = y[i], y[n + i]
        j = i - 1 if i > 0 else n - 1
        gap = y[j] - x - p["l"] + (road if i == 0 else 0.0)
        dv = v - y[n + j]
        wanted = p["s0"] + p["s1"] * math.sqrt(v / p["v0"]) + p["T"] * v + v * dv / (2 * math.sqrt(p["a"] * p["b"]))
        out[i] = v
        out[n + i] = p["a"] * (1 - (v / p["v0"]) ** p["delta"] - (wanted / gap) ** 2)
    return out


def test_idm_matches_independent_integration() -> None:
    """A ring of 8 vehicles, with a nonzero s1 and non-default parameters,
    against the equations integrated by a different solver from a loop
    written here."""
    n, road = 8, 400.0
    p = {"v0": 25.0, "T": 1.2, "a": 1.1, "b": 2.0, "delta": 3.0, "s0": 1.5, "s1": 2.5, "l": 4.0}
    rng = np.random.default_rng(5)
    x0 = -(road / n) * np.arange(n) + rng.uniform(-8, 8, n)
    v0 = rng.uniform(5, 15, n)
    y0 = np.concatenate([x0, v0])
    run = simulate("PM-199", initial=[float(v) for v in y0], max_time=80.0, vehicles=n, road_length=road,
                   desired_speed=p["v0"], time_headway=p["T"], max_acceleration=p["a"],
                   comfortable_deceleration=p["b"], acceleration_exponent=p["delta"],
                   jam_distance=p["s0"], jam_distance_1=p["s1"], vehicle_length=p["l"])
    ref = solve_ivp(_reference_rhs, (0.0, 80.0), y0, method="LSODA", rtol=1e-11, atol=1e-12,
                    args=(n, road, p), t_eval=run.t)
    assert ref.success
    speeds = ref.y[n:]
    assert np.allclose(run.series["mean_speed"], speeds.mean(axis=0), rtol=0, atol=1e-7)
    assert np.allclose(run.series["lowest_speed"], speeds.min(axis=0), rtol=0, atol=1e-7)
    assert np.allclose(run.series["highest_speed"], speeds.max(axis=0), rtol=0, atol=1e-7)
    assert np.allclose(run.events["speed"], speeds[:, -1], rtol=0, atol=1e-7)
    assert np.allclose(run.events["position"], ref.y[:n, -1] % road, rtol=0, atol=1e-6)
    assert np.allclose(run.series["flow"], speeds.mean(axis=0) * n / road, rtol=0, atol=1e-9)
    # the speeds did change: the comparison is not of a state at rest
    assert np.ptp(run.series["mean_speed"]) > 1.0


def test_idm_free_road_closed_forms() -> None:
    """With nothing ahead Eq. 6 is dv/dt = a [1 - (v/v0)^delta].  For delta = 1
    the source states an exponential approach with relaxation time v0/a; for
    delta = 4 the equation integrates to t = (v0/a) [atanh(u) + atan(u)] / 2
    with u = v/v0."""
    far = {"road": "line", "vehicles": 1, "obstacle_gap": 1e9}
    run = simulate("PM-199", max_time=120.0, acceleration_exponent=1.0, **far)
    exact = V0 * (1.0 - np.exp(-A * run.t / V0))
    assert np.allclose(run.series["mean_speed"], exact, rtol=0, atol=1e-8)
    assert np.allclose(run.series["acceleration_of_first_vehicle"], A * np.exp(-A * run.t / V0),
                       rtol=0, atol=1e-8)

    run = simulate("PM-199", max_time=120.0, **far)
    u = run.series["mean_speed"][1:] / V0
    assert np.allclose(run.t[1:], V0 / A * 0.5 * (np.arctanh(u) + np.arctan(u)), rtol=1e-8)
    assert run.scalars["hardest_braking"] < 0 and run.scalars["lowest_speed_seen"] == 0.0


def test_idm_zero_to_100_in_45_seconds() -> None:
    """Sec. III: a = 0.73 m/s^2 'corresponds to a free-road acceleration from
    v = 0 to v = 100 km/h within 45 s'.  The source's own equation gives
    43.2 s (closed form above), which is within 45 s; the run must give the
    same 43.2 s."""
    u = 100.0 / 120.0
    exact = V0 / A * 0.5 * (math.atanh(u) + math.atan(u))
    assert exact == pytest.approx(43.2348, abs=1e-4)
    run = simulate("PM-199", max_time=60.0, road="line", vehicles=1, obstacle_gap=1e9)
    reached = float(np.interp(100.0 / 3.6, run.series["mean_speed"], run.t))
    assert reached == pytest.approx(exact, abs=2e-3)  # linear interpolation between rows 0.3 s apart
    assert 40.0 < reached < 45.0


def test_idm_equilibrium_speeds_of_eqs_8_to_11() -> None:
    """Homogeneous traffic on a ring settles at the speed at which the gap is the
    equilibrium gap of Eq. 8; for delta = 1 and delta = 2 with s0 = 0 that speed
    is given in closed form by Eqs. 9 and 10."""
    n, road = 10, 1000.0
    gap = road / n - LENGTH
    eq9 = gap ** 2 / (2 * V0 * T ** 2) * (-1 + math.sqrt(1 + 4 * T ** 2 * V0 ** 2 / gap ** 2))
    eq10 = V0 / math.sqrt(1 + V0 ** 2 * T ** 2 / gap ** 2)
    start = [*(-(road / n) * i for i in range(n)), *([5.0] * n)]  # equal gaps, all too slow
    for delta, expected in ((1.0, eq9), (2.0, eq10)):
        run = simulate("PM-199", initial=start, max_time=3000.0, vehicles=n, road_length=road,
                       acceleration_exponent=delta, jam_distance=0.0)
        assert run.series["mean_speed"][0] == 5.0
        assert run.scalars["final_mean_speed"] == pytest.approx(expected, rel=1e-9)
        assert run.scalars["final_highest_speed"] - run.scalars["final_lowest_speed"] < 1e-9
        assert analytic.idm_equilibrium_speed(gap, acceleration_exponent=delta,
                                              jam_distance=0.0) == pytest.approx(expected, rel=1e-12)
    # Eq. 11, the limit of a large exponent: min(v0, (s - s0)/T)
    for s in (10.0, 30.0, 80.0):
        assert analytic.idm_equilibrium_speed(s, acceleration_exponent=4000.0) == pytest.approx(
            min(V0, (s - S0) / T), rel=2e-3)
    # the run started in equilibrium stays there (no perturbation)
    still = simulate("PM-199", max_time=50.0, vehicles=n, road_length=road, perturbation=0.0)
    assert np.ptp(still.series["mean_speed"]) < 1e-9
    assert still.series["mean_speed"][0] == pytest.approx(analytic.idm_equilibrium_speed(gap), rel=1e-12)
    # Fig. 3 caption: 40.5 km/h 'corresponding to an equilibrium distance s_e = 20 m' (20.13 by Eq. 8)
    assert analytic.idm_equilibrium_gap(40.5 / 3.6) == pytest.approx(20.0, abs=0.2)
    # Fig. 1: the equilibrium flow of the standard parameters peaks at about 1750 vehicles/h
    # near 25 vehicles/km (read off the curve to about 50 vehicles/h and 5 vehicles/km)
    rho = np.linspace(5.0, 140.0, 271)
    flow = np.array([3600.0 * analytic.idm_equilibrium_flow(r / 1000.0) for r in rho])
    assert flow.max() == pytest.approx(1750.0, abs=50.0) and abs(rho[flow.argmax()] - 25.0) < 5.0
    # Sec. II E: for high densities Q is about [1 - rho (l + s0)]/T
    assert flow[-1] == pytest.approx(3600.0 * (1 - 0.140 * (LENGTH + S0)) / T, rel=0.02)


def test_idm_figure_3_approach_to_the_equilibrium_gap() -> None:
    """Fig. 3: a vehicle 10 m behind a queue driving at 40.5 km/h, starting at
    the same speed.  Standard parameters: the gap rises to 20 m without
    oscillation, the speed dips to about 35.5 km/h.  With b = 10 m/s^2: damped
    oscillation, the gap overshoots to about 22.5 m near t = 12 s, the speed
    dips to about 33 km/h and then exceeds the queue's, about 41.5 km/h near
    t = 16 s.  The curves are read to about 1 km/h, 0.5 m and 1.5 s."""
    v = 40.5 / 3.6
    setting = {"road": "line", "vehicles": 1, "initial_speed": v, "obstacle_gap": 10.0,
               "obstacle_speed": v, "max_time": 40.0}
    se = analytic.idm_equilibrium_gap(v)

    run = simulate("PM-199", **setting)
    gap, speed = run.series["smallest_gap"], 3.6 * run.series["mean_speed"]
    assert gap[0] == 10.0 and gap[-1] == pytest.approx(se, abs=0.01)
    assert gap.max() < se + 0.05                      # no overshoot visible on the figure's scale
    assert speed.min() == pytest.approx(35.5, abs=1.0) and run.t[speed.argmin()] == pytest.approx(2.5, abs=1.5)
    assert speed.max() < 40.5 + 0.05

    run = simulate("PM-199", comfortable_deceleration=10.0, **setting)
    gap, speed = run.series["smallest_gap"], 3.6 * run.series["mean_speed"]
    assert gap.max() == pytest.approx(22.5, abs=0.5) and run.t[gap.argmax()] == pytest.approx(12.0, abs=1.5)
    assert speed.min() == pytest.approx(33.0, abs=1.0)
    assert speed.max() == pytest.approx(41.5, abs=1.0) and run.t[speed.argmax()] == pytest.approx(16.0, abs=1.5)
    assert gap[-1] == pytest.approx(se, abs=0.1)


def test_idm_figure_2_braking_for_an_obstacle() -> None:
    """Fig. 2: one vehicle starts from rest 2.5 km before a standing obstacle.
    Standard parameters: it reaches about 113 km/h and brakes hardest, with about
    1.7 m/s^2 ('of the order of b' = 1.67), near t = 108 s.  With a = 2 m/s^2:
    about 2.2 m/s^2 near t = 89 s.  With b = 5 m/s^2: about 3.7 m/s^2 near
    t = 105 s.  Read to about 0.25 m/s^2, 3 km/h and 2 s.  The vehicle stops at
    the jam distance s0 from the obstacle."""
    setting = {"road": "line", "vehicles": 1, "max_time": 150.0}
    for change, braking, when in (({}, 1.7, 108.0), ({"max_acceleration": 2.0}, 2.2, 89.0),
                                  ({"comfortable_deceleration": 5.0}, 3.7, 105.0)):
        run = simulate("PM-199", **setting, **change)
        acc = run.series["acceleration_of_first_vehicle"]
        assert run.scalars["hardest_braking"] == pytest.approx(braking, abs=0.25)
        assert run.scalars["hardest_braking"] >= -acc.min() - 1e-12  # followed between the rows
        assert run.t[acc.argmin()] == pytest.approx(when, abs=2.0)
        assert acc[0] == pytest.approx(change.get("max_acceleration", A), rel=1e-6)
        assert run.scalars["final_smallest_gap"] == pytest.approx(S0, abs=1e-3)
        assert abs(run.scalars["final_mean_speed"]) < 1e-4
        assert run.scalars["smallest_gap_seen"] > 0  # no collision
        if not change:
            assert 3.6 * run.series["highest_speed"].max() == pytest.approx(113.0, abs=3.0)


def test_idm_ring_instability_and_jam() -> None:
    """Sec. II D and Fig. 4: on a circular road traffic is stable at very low
    density and unstable at intermediate densities, where a small perturbation
    grows into a jam.  In the jam the vehicles stand a jam distance apart
    (density about 140 vehicles/km, flow 0); the outflow from the jam is the
    equilibrium flow at the density between jams, 1689 vehicles/h in the source
    (Fig. 5 caption).

    The source does not give the length of its road.  On the two rings tried
    when this test was written (2.5 km and 5 km) the outflow computed this way
    was 1720 and 1683 vehicles/h; the 5 km ring is compared with 1689 to 2 %.
    """
    calm = simulate("PM-199", max_time=1500.0, vehicles=20, road_length=2500.0)       # 8 vehicles/km
    spread = calm.series["highest_speed"] - calm.series["lowest_speed"]
    assert spread[0] == pytest.approx(1.0)                # the perturbation: one vehicle 1 m/s slower
    assert np.all(np.diff(spread[::25]) < 0)              # it dies away steadily ...
    assert spread[-1] < 1e-3                              # ... to less than a thousandth in 1500 s

    run = simulate("PM-199", max_time=6000.0, vehicles=200, road_length=5000.0)       # 40 vehicles/km
    assert run.series["highest_speed"][0] - run.series["lowest_speed"][0] == pytest.approx(1.0)
    assert run.scalars["late_speed_range"] > 20.0                                    # stop and go
    gap, speed = run.events["gap"], run.events["speed"]
    density = 1000.0 / (gap + LENGTH)                                                 # Eq. 12, per km
    assert density.max() == pytest.approx(140.0, rel=0.05)
    assert abs(speed.min()) < 0.2                                                     # flow 0 in the jam
    outflow = 3600.0 * analytic.idm_equilibrium_flow(density.min() / 1000.0)
    assert outflow == pytest.approx(1689.0, rel=0.02)
    # the number of vehicles is conserved on the ring: positions stay ordered
    assert run.scalars["smallest_gap_seen"] > 0
