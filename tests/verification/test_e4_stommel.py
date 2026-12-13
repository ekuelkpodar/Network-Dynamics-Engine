"""PM-292 Stommel's two-box model (Stommel 1961) against results that do not
come from the engine: the two equations worked by hand, the source's solution
for a vessel without exchange, the three steady states of its Fig. 6 and
Table I and their kinds, the single steady state of its Fig. 8 in closed form,
the condition for three steady states, and the jump to the other regime that
does not undo itself."""

from __future__ import annotations

import math

import numpy as np
import pytest

from unde import analytic, ensemble, simulate
from unde.engines.e4_boxes import stommel_tendency
from unde.engines.e4_ode import SYSTEMS

MODEL = "PM-292"
#: the case of the source's Fig. 7 and Table I
R, DELTA, LAM = 2.0, 1.0 / 6.0, 0.2


def _run(start: tuple[float, float], until: float = 60.0, **params: float) -> dict[str, float]:
    out = simulate(MODEL, None, params, initial=np.array(start), max_time=until).scalars
    return {k: float(v) for k, v in out.items()}


def test_right_hand_side_is_the_two_vessel_equations_by_hand() -> None:
    """x = 0.5, y = 0.25, R = 2, delta = 0.5, lambda = 0.25: f = (-0.25 + 1) / 0.25 = 3,
    dy/dtau = 1 - 0.25 - 3 * 0.25 = 0, dx/dtau = 0.5 * 0.5 - 3 * 0.5 = -1.25.
    With y = 0.75 and R = 1: f = (-0.75 + 0.5) / 0.25 = -1, and its absolute
    value enters: dy/dtau = 1 - 0.75 - 0.75 = -0.5, dx/dtau = 0.25 - 0.5 = -0.25."""
    assert stommel_tendency(0.5, 0.25, 2.0, 0.5, 0.25) == pytest.approx((-1.25, 0.0), abs=1e-15)
    assert stommel_tendency(0.5, 0.75, 1.0, 0.5, 0.25) == pytest.approx((-0.25, -0.5), abs=1e-15)
    system = SYSTEMS["stommel"]
    ctx = {"R": 1.0, "delta": 0.5, "lam": 0.25}
    assert system.rhs(0.0, np.array([0.5, 0.75]), ctx) == pytest.approx([-0.25, -0.5], abs=1e-15)
    assert system.series(np.array([0.5, 0.75]), ctx) == pytest.approx([0.5, 0.75, -1.0], abs=1e-15)


def test_without_exchange_each_vessel_relaxes_as_the_single_vessel() -> None:
    """A pipe of enormous resistance carries no flow, and the source's solution
    for one vessel applies: y = 1 + (y0 - 1) exp(-tau), x = 1 + (x0 - 1) exp(-delta tau)."""
    x0, y0, delta = 0.2, 0.7, 1.0 / 6.0
    run = simulate(MODEL, None, {"resistance": 1e12, "transfer_ratio": delta},
                   initial=np.array([x0, y0]), max_time=12.0)
    t = run.t
    assert run.series["temperature"] == pytest.approx(1 + (y0 - 1) * np.exp(-t), abs=1e-9)
    assert run.series["salinity"] == pytest.approx(1 + (x0 - 1) * np.exp(-delta * t), abs=1e-9)


def test_three_steady_states_of_figure_6_and_table_1() -> None:
    """'In the case R = 2, delta = 1/6, lambda = 1/5 there are three intersections
    ... the corresponding approximate values of the roots are f = -1.1, -0.30,
    +0.23'; Table I lists X = 0.13, 0.36, 0.42 and Y = 0.48, 0.77, 0.81.  The
    source read these off a graph and calls them approximate: they are compared
    to within 0.04 in f and 0.015 in X and Y (the exact values are f = -1.068,
    -0.307, +0.219; X = 0.135, 0.352, 0.432; Y = 0.484, 0.765, 0.820)."""
    states = analytic.stommel_equilibria(R, DELTA, LAM)
    assert len(states) == 3
    table = [(-1.10, 0.13, 0.48), (-0.30, 0.36, 0.77), (0.23, 0.42, 0.81)]
    for (f, x, y), (f_s, x_s, y_s) in zip(states, table, strict=True):
        assert abs(f - f_s) < 0.04 and abs(x - x_s) < 0.015 and abs(y - y_s) < 0.015
        # each is a steady state of the equations as written in the source
        assert x == pytest.approx(1 / (1 + abs(f) / DELTA), abs=1e-12)
        assert y == pytest.approx(1 / (1 + abs(f)), abs=1e-12)
        assert LAM * f == pytest.approx(-y + R * x, abs=1e-12)
        assert stommel_tendency(x, y, R, DELTA, LAM) == pytest.approx((0.0, 0.0), abs=1e-12)
    # the runs: a start with warm, fresh water ends at point a, one with warm, salty water at c
    a, _, c = states
    cold = _run((0.1, 0.6))
    assert cold["final_flow"] == pytest.approx(a[0], abs=1e-8)
    assert (cold["final_salinity"], cold["final_temperature"]) == pytest.approx(a[1:], abs=1e-8)
    assert cold["salinity_dominated"] == 0 and cold["late_change"] < 1e-8
    salty = _run((0.9, 0.9))
    assert salty["final_flow"] == pytest.approx(c[0], abs=1e-8)
    assert (salty["final_salinity"], salty["final_temperature"]) == pytest.approx(c[1:], abs=1e-8)
    assert salty["salinity_dominated"] == 1


def _jacobian(x: float, y: float, ratio: float, delta: float, lam: float) -> np.ndarray:
    """Derivatives of (dx/dtau, dy/dtau) by central differences."""
    h = 1e-6
    out = np.empty((2, 2))
    for col, (dx, dy) in enumerate(((h, 0.0), (0.0, h))):
        up = np.array(stommel_tendency(x + dx, y + dy, ratio, delta, lam))
        down = np.array(stommel_tendency(x - dx, y - dy, ratio, delta, lam))
        out[:, col] = (up - down) / (2 * h)
    return out


def test_kinds_of_the_steady_states_as_in_table_1() -> None:
    """Table I: a is a stable node, b a saddle, c a stable spiral, and the single
    state g of Fig. 8 (R = 2, delta = 1, lambda = 1/5) a stable node.  The
    source's conditions are checked against the eigenvalues of the linearised
    equations, found here by differencing the right-hand side."""
    cases = [(R, DELTA, LAM, ["stable node", "saddle", "stable spiral"]), (R, 1.0, LAM, ["stable node"])]
    for ratio, delta, lam, kinds in cases:
        states = analytic.stommel_equilibria(ratio, delta, lam)
        assert [analytic.stommel_equilibrium_type(ratio, delta, lam, f) for f, _, _ in states] == kinds
        for (_f, x, y), kind in zip(states, kinds, strict=True):
            values = np.linalg.eigvals(_jacobian(x, y, ratio, delta, lam))
            if kind == "saddle":
                assert values.imag == pytest.approx(0.0, abs=1e-6) and values.real.min() < 0 < values.real.max()
            elif kind == "stable node":
                assert values.imag == pytest.approx(0.0, abs=1e-6) and values.real.max() < 0
            else:
                assert abs(values.imag).min() > 0.1 and values.real.max() < 0


def test_approach_to_the_spiral_point_turns_at_the_linearised_frequency() -> None:
    """Near point c the departure from it is exp(-0.912 tau) cos(1.823 tau + phase):
    the eigenvalues -0.912 +- 1.823 i of the source's linearised equations with
    its coefficients a, b, c, d (case 2 of the appendix).  The flow f crosses its
    steady value every half turn, pi / 1.823 time units apart."""
    f_c, x_c, y_c = analytic.stommel_equilibria(R, DELTA, LAM)[2]
    # case (2) of the appendix: the matrix of (x', y') is [[c, d], [a, b]]
    a = -R * y_c / LAM
    b = -1 + (2 * y_c - R * x_c) / LAM
    c = -DELTA - (2 * R * x_c - y_c) / LAM
    d = x_c / LAM
    root = np.linalg.eigvals(np.array([[c, d], [a, b]]))[0]
    assert abs(root.imag) == pytest.approx(1.823, abs=1e-3) and root.real == pytest.approx(-0.912, abs=1e-3)
    run = simulate(MODEL, None, {}, initial=np.array([x_c + 1e-4, y_c]), max_time=8.0)
    departure = run.series["flow"] - f_c
    change = np.flatnonzero(np.diff(np.sign(departure)) != 0)
    assert change.size >= 4
    # crossing times by linear interpolation between recorded rows (0.04 apart)
    at = run.t[change] + (run.t[1] - run.t[0]) * departure[change] / (departure[change] - departure[change + 1])
    assert np.diff(at) == pytest.approx(math.pi / abs(root.imag), abs=2e-3)


def test_single_steady_state_of_figure_8_in_closed_form() -> None:
    """R = 2, delta = 1, lambda = 1/5: with delta = 1, x = y = 1 / (1 + f) and
    lambda f (1 + f) = R - 1, so f = (sqrt(21) - 1) / 2 = 1.791 and x = y = 0.358.
    Table I prints f = 1.76 and X = Y = 0.36."""
    f = (math.sqrt(21.0) - 1.0) / 2.0
    states = analytic.stommel_equilibria(2.0, 1.0, 0.2)
    assert len(states) == 1 and states[0] == pytest.approx((f, 1 / (1 + f), 1 / (1 + f)), abs=1e-12)
    assert round(states[0][1], 2) == 0.36 and abs(f - 1.76) < 0.04
    for start in ((0.0, 0.0), (0.1, 0.9), (0.9, 0.1), (1.0, 1.0)):
        end = _run(start, transfer_ratio=1.0)
        assert end["final_flow"] == pytest.approx(f, abs=1e-8)
        assert end["final_salinity"] == pytest.approx(1 / (1 + f), abs=1e-8)
        assert end["final_temperature"] == pytest.approx(1 / (1 + f), abs=1e-8)


def test_condition_for_three_steady_states() -> None:
    """'the necessary condition for three intersections is R delta < 1 if R > 1
    ... To be a sufficient condition lambda must also be small enough'; 'the
    choice R = 2, delta = 1 gives only one intersection ... for any one choice of
    lambda'; 'in the case lambda = 1, it cuts at d only'."""
    for lam in (0.01, 0.05, 0.2, 1.0, 5.0):
        assert len(analytic.stommel_equilibria(2.0, 1.0, lam)) == 1
        assert len(analytic.stommel_equilibria(2.0, 0.5, lam)) == 1  # R delta = 1
    assert len(analytic.stommel_equilibria(R, DELTA, 1.0)) == 1
    assert analytic.stommel_equilibria(R, DELTA, 1.0)[0][0] > 0
    # the limit in lambda, against a count of the roots on either side of it
    limit = analytic.stommel_resistance_limit(R, DELTA)
    assert len(analytic.stommel_equilibria(R, DELTA, limit * 0.999)) == 3
    assert len(analytic.stommel_equilibria(R, DELTA, limit * 1.001)) == 1
    # and against a direct search for the steepest line through the origin that touches phi
    g = np.linspace(1e-3, 20.0, 2_000_001)
    slope = (1 / (1 + g) - R / (1 + g / DELTA)) / g
    assert limit == pytest.approx(float(slope.max()), abs=1e-9)
    assert analytic.stommel_resistance_limit(2.0, 1.0) == 0.0


def test_a_larger_resistance_tips_the_flow_and_it_does_not_come_back() -> None:
    """'a slight change in lambda could cause the temperature dominated circulation
    at a to jump over to the reverse salinity circulation at c, and it would then
    stay there even when lambda was restored to its original value.'"""
    limit = analytic.stommel_resistance_limit(R, DELTA)
    a = analytic.stommel_equilibria(R, DELTA, LAM)[0]
    # below the limit the temperature-driven flow persists
    held = _run(a[1:], resistance=limit * 0.97)
    assert held["final_flow"] < 0 and held["salinity_dominated"] == 0
    # above it the vessels go over to the salinity-driven flow
    tipped = _run(a[1:], until=200.0, resistance=limit * 1.03)
    assert tipped["final_flow"] > 0 and tipped["late_change"] < 1e-8
    # lambda restored: the flow stays salinity-driven, at point c
    back = _run((tipped["final_salinity"], tipped["final_temperature"]))
    c = analytic.stommel_equilibria(R, DELTA, LAM)[2]
    assert back["final_flow"] == pytest.approx(c[0], abs=1e-8) and back["salinity_dominated"] == 1


def test_random_starts_reach_one_of_the_two_stable_states() -> None:
    """Every start in the unit square ends at a or at c (b is a saddle); both are reached."""
    runs = ensemble(MODEL, None, {"start": "random"}, n=60, max_time=80.0, seed=4)
    flows = np.asarray(runs.scalars["final_flow"], np.float64)
    a, _, c = analytic.stommel_equilibria(R, DELTA, LAM)
    at_a, at_c = np.isclose(flows, a[0], atol=1e-7), np.isclose(flows, c[0], atol=1e-7)
    assert np.all(at_a | at_c) and at_a.any() and at_c.any()
    assert np.array_equal(np.asarray(runs.scalars["salinity_dominated"]), at_c.astype(int))
