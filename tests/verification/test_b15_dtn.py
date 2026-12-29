"""PM-482, store-carry-forward message propagation on a two-way highway.

Checked against A. Agarwal, D. Starobinski and T. D. C. Little, IEEE Trans.
ITS 13 (2012) 249-263 (authors' technical report of 14 August 2011): the
simulated speed lies between the bounds of Theorems 4.3 and 4.4; in regime I
it equals the vehicle speed (Section 4.7); dense traffic reaches the radio
speed and sparse traffic the vehicle speed (Fig. 5); faster vehicles carry
messages faster, about 200 m/s at 10 m/s and 15 vehicles/km (Fig. 8); the
disconnection probabilities match Eqs. 18, 23 and 33.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from unde import simulate
from unde.analytic import (
    dtn_disconnect_probability,
    dtn_phase_distances,
    dtn_regime,
    dtn_speed_bound,
)
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-482")


def _speed(seeds: int = 4, **params: float) -> float:
    return float(np.mean([simulate(MODEL, None, params, seed=s).scalars["average_speed"]
                          for s in range(seeds)]))


def test_bounds_enclose_the_simulated_speed() -> None:
    """Theorems 4.3 and 4.4 (v_radio infinite): lower <= simulated <= upper in regime III,
    symmetric and asymmetric; the upper bound also holds for v_radio = 1000 (the Remark
    after Theorem 4.3), and in regime II only the upper bound is finite-gain."""
    for le, lw in ((12, 12), (15, 15), (20, 20), (8, 30), (30, 8)):
        assert dtn_regime(le / 1000, lw / 1000, 125) == 3
        lo = dtn_speed_bound(le / 1000, lw / 1000, 125, 20, "lower")
        up = dtn_speed_bound(le / 1000, lw / 1000, 125, 20, "upper")
        sim = _speed(east=le, west=lw, radio=0)
        assert 20 < lo < sim < up, (le, lw, lo, sim, up)
        assert _speed(seeds=2, east=le, west=lw) < up
    for le, lw in ((10, 10), (7, 9)):
        assert dtn_regime(le / 1000, lw / 1000, 125) == 2
        assert dtn_speed_bound(le / 1000, lw / 1000, 125, 20, "lower") == 20
        assert 20 < _speed(east=le, west=lw, radio=0) < dtn_speed_bound(
            le / 1000, lw / 1000, 125, 20, "upper")


def test_regime_one_gives_no_gain() -> None:
    """Section 4.7: when e^{-lambda_e R} + e^{-lambda_w R} >= 1 the average speed is the
    vehicle speed; runs stop at the wait horizon having gained under 5% over v."""
    for le, lw in ((5, 5), (3, 6), (1, 3)):
        assert math.exp(-le * 0.125) + math.exp(-lw * 0.125) >= 1
        assert dtn_regime(le / 1000, lw / 1000, 125) == 1
        assert dtn_speed_bound(le / 1000, lw / 1000, 125, 20, "upper") == 20
        r = simulate(MODEL, None, {"east": le, "west": lw}, seed=0)
        assert r.stop_reason == "time-limit" and r.scalars["horizon_reached"]
        assert 20 <= r.scalars["average_speed"] < 21


def test_dense_traffic_reaches_radio_speed() -> None:
    """Fig. 5: above 50 vehicles/km the network is connected and messages move at
    v_radio = 1000 m/s; every eastbound vehicle is reached."""
    for d in (50, 100):
        r = simulate(MODEL, None, {"east": d, "west": d}, seed=1)
        assert r.stop_reason == "absorbed" and r.scalars["vehicles_reached"] == 10000
        assert r.scalars["average_speed"] > 990


def test_speed_rises_with_density_figure_5() -> None:
    """Fig. 5 (equal densities): the speed stays at v below about 6 vehicles/km, rises
    through the medium densities and saturates at v_radio."""
    speeds = [_speed(seeds=2, east=d, west=d) for d in (4, 10, 15, 20, 25, 30, 50)]
    assert speeds[0] < 21 and speeds[-1] > 990
    assert all(a < b for a, b in itertools.pairwise(speeds[:-1]))
    assert 50 < speeds[1] < 200 and 700 < speeds[4] < 1000


def test_more_mobility_helps_figure_8() -> None:
    """Fig. 8: at 15 vehicles/km in each direction the message speed grows with the vehicle
    speed, to about 200 m/s at 10 m/s."""
    speeds = [_speed(seeds=3, speed=v) for v in (1, 2, 5, 10)]
    assert all(a < b for a, b in itertools.pairwise(speeds))
    assert 150 < speeds[-1] < 250


def test_disconnect_probability_closed_forms() -> None:
    """Eqs. 18, 23 and 33 against the series of Eqs. 13 + 17 and 31 + 32, and E[D_1] grows
    without bound as the densities approach the convergence boundary."""
    n = np.arange(1, 5001, dtype=float)
    for le, lw in ((0.012, 0.009), (0.03, 0.02), (0.02, 0.05)):
        for kind, cell, shift in (("upper", 125.0, 0), ("lower", 62.5, 1)):
            qe, pw = math.exp(-le * cell), 1 - math.exp(-lw * cell)
            series = float(np.sum((1 - pw ** n) * (1 - qe) * qe ** (n + shift)))
            assert math.isclose(dtn_disconnect_probability(le, lw, 125, kind), series,
                                rel_tol=1e-12)
        qe, pw = math.exp(-le * 125), 1 - math.exp(-lw * 125)
        eq23 = (1 - qe) * (1 + qe * pw / (1 - qe * pw))
        assert math.isclose(1 - dtn_disconnect_probability(le, lw, 125), eq23, rel_tol=1e-12)
    edge = math.log(2) / 125
    d1 = [dtn_phase_distances(edge * f, edge * f, 125)[0] for f in (1.5, 1.1, 1.02)]
    assert d1[0] < d1[1] < d1[2]
    assert math.isinf(dtn_phase_distances(edge * 0.99, edge * 0.99, 125)[0])
