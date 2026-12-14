"""Verification of the second-order traffic flow model of Aw and Rascle (PM-280).

Source: Aw, Rascle, 'Resurrection of "Second Order" Models of Traffic Flow',
SIAM J. Appl. Math. 60 (2000), read as the authors' preprint 1999-008 of the
Conservation Laws Preprint Server.

The source has no numbers and no computed figures; it has the equations and
the solution of the Riemann problem in closed form.  Two kinds of check:

* The exact solution in ``unde.analytic`` against the source: the five cases
  of Sec. 3 worked by hand; the Rankine-Hugoniot relations (Eq. 2.24) and the
  Lax inequalities (Eq. 2.28) for the shock; that the sampled solution is a
  weak solution of the conservative system (Eq. 2.10), by an integral that
  uses only the equations; Principles B and C (bounds of Eq. 4.4, no wave
  faster than the cars); and the discontinuous dependence on the data next
  to the vacuum (Sec. 4, perturbations (v) to (vii)).
* The engine (Godunov scheme) against that exact solution: one step worked
  by hand; convergence under refinement; conservation of cars; the invariant
  region; the plateau between the waves and the positions of the fronts.

Observed and not asserted beyond what is stated in the tests: the distance of
the density from the exact solution falls by a factor 0.25 to 0.57 per
fourfold refinement (order between 0.4 and 1; a first-order scheme resolves
a contact discontinuity with order 1/2).  The distance of the velocity does
not always fall from one grid to the next (gamma = 0.5 with the default
data: 1.03e-4 with 1600 cells, 1.07e-4 with 6400), because the velocity in
the few cells of a smeared contact discontinuity keeps a deviation of fixed
size; it is not asserted.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import unde
import unde.analytic as an
from unde.engines.e4_roadflow import godunov_step, velocities

MODEL = "PM-280"

#: (rho_left, v_left, rho_right, v_right, gamma), one set per case of the source's Sec. 3
CASE_1 = (0.4, 0.5, 0.6, 0.2, 1.0)
CASE_2 = (0.5, 0.25, 0.2, 0.34, 2.0)
CASE_3 = (0.3, 0.2, 0.4, 0.9, 2.0)
CASE_4 = (0.5, 0.3, 0.0, 0.0, 1.0)
CASE_5 = (0.0, 0.0, 0.5, 0.3, 1.0)
ALL_CASES = (CASE_1, CASE_2, CASE_3, CASE_4, CASE_5,
             (0.4, 0.5, 0.6, 0.2, 0.5), (0.9, 0.1, 0.3, 0.6, 3.0), (0.2, 0.7, 0.9, 0.0, 1.5))


def _params(data: tuple[float, float, float, float, float], cells: int = 400) -> dict[str, float]:
    return {"rho_left": data[0], "v_left": data[1], "rho_right": data[2], "v_right": data[3],
            "gamma": data[4], "cells": cells}


def test_cases_and_middle_states_of_section_3() -> None:
    # Case 1: w(left) = 0.5 + 0.4 = 0.9; middle state p = 0.9 - 0.2, so rho_0 = 0.7; shock speed
    # (0.7 * 0.2 - 0.4 * 0.5) / (0.7 - 0.4) = -0.2; contact discontinuity at v_right = 0.2
    assert an.aw_rascle_case(*CASE_1) == 1
    assert an.aw_rascle_middle_state(*CASE_1) == pytest.approx((0.7, 0.2), abs=1e-14)
    waves = an.aw_rascle_waves(*CASE_1)
    assert waves["shock"] == pytest.approx(-0.2, abs=1e-14) and waves["contact"] == 0.2
    assert math.isnan(waves["fan_tail"]) and math.isnan(waves["fan_head"])
    rho, v = an.aw_rascle_riemann(*CASE_1, [-0.3, -0.1, 0.1, 0.3])
    assert rho == pytest.approx([0.4, 0.7, 0.7, 0.6], abs=1e-14)
    assert v == pytest.approx([0.5, 0.2, 0.2, 0.2], abs=1e-14)

    # Case 2 with gamma = 2: w(left) = 0.25 + 0.25 = 0.5; v_left <= 0.34 <= 0.5; p_0 = 0.16, rho_0 = 0.4;
    # fan from lambda_1(left) = 0.25 - 2 * 0.25 = -0.25 to lambda_1(middle) = 0.34 - 2 * 0.16 = 0.02;
    # in the fan x/t = w - 3 rho^2: at x/t = -0.1, rho = sqrt(0.2), v = 0.5 - 0.2 = 0.3
    assert an.aw_rascle_case(*CASE_2) == 2
    assert an.aw_rascle_middle_state(*CASE_2) == pytest.approx((0.4, 0.34), abs=1e-14)
    waves = an.aw_rascle_waves(*CASE_2)
    assert (waves["fan_tail"], waves["fan_head"], waves["contact"]) == pytest.approx((-0.25, 0.02, 0.34), abs=1e-14)
    assert math.isnan(waves["shock"])
    rho, v = an.aw_rascle_riemann(*CASE_2, [-0.3, -0.1, 0.1, 0.4])
    assert rho == pytest.approx([0.5, math.sqrt(0.2), 0.4, 0.2], abs=1e-14)
    assert v == pytest.approx([0.25, 0.3, 0.34, 0.34], abs=1e-14)

    # Case 3: w(left) = 0.2 + 0.09 = 0.29 < v_right: the fan reaches the vacuum at 0.29
    assert an.aw_rascle_case(*CASE_3) == 3
    assert an.aw_rascle_middle_state(*CASE_3)[0] == 0.0
    waves = an.aw_rascle_waves(*CASE_3)
    assert (waves["fan_tail"], waves["fan_head"], waves["contact"]) == pytest.approx((0.02, 0.29, 0.9), abs=1e-14)
    rho, v = an.aw_rascle_riemann(*CASE_3, [0.0, 0.17, 0.5, 1.0])
    assert rho == pytest.approx([0.3, 0.2, 0.0, 0.4], abs=1e-14)      # at 0.17: 3 rho^2 = 0.12
    assert v[[0, 1, 3]] == pytest.approx([0.2, 0.25, 0.9], abs=1e-14) and math.isnan(v[2])

    # Case 4 (empty road ahead): the fan alone, from 0.3 - 0.5 = -0.2 to w(left) = 0.8; no contact
    assert an.aw_rascle_case(*CASE_4) == 4
    waves = an.aw_rascle_waves(*CASE_4)
    assert (waves["fan_tail"], waves["fan_head"]) == pytest.approx((-0.2, 0.8), abs=1e-14)
    assert math.isnan(waves["contact"])
    rho, v = an.aw_rascle_riemann(*CASE_4, [-0.5, 0.0, 0.4, 0.9])
    assert rho == pytest.approx([0.5, 0.4, 0.2, 0.0], abs=1e-14)      # x/t = 0.8 - 2 rho
    assert v[:3] == pytest.approx([0.3, 0.4, 0.6], abs=1e-14) and math.isnan(v[3])

    # Case 5 (empty road behind): the contact discontinuity alone
    assert an.aw_rascle_case(*CASE_5) == 5
    rho, v = an.aw_rascle_riemann(*CASE_5, [-0.1, 0.2, 0.31])
    assert list(rho) == [0.0, 0.0, 0.5] and v[2] == 0.3 and np.isnan(v[:2]).all()

    # the eigenvalues of Eq. 2.7 and the pressure of Eq. 2.2
    assert an.aw_rascle_eigenvalues(0.5, 0.25, 2.0) == pytest.approx((-0.25, 0.25), abs=1e-15)
    assert an.aw_rascle_pressure([0.0, 0.5, 2.0], 2.0) == pytest.approx([0.0, 0.25, 4.0])
    with pytest.raises(ValueError, match="gamma"):
        an.aw_rascle_case(0.4, 0.5, 0.6, 0.2, 0.0)
    with pytest.raises(ValueError, match="densities"):
        an.aw_rascle_riemann(-0.1, 0.5, 0.6, 0.2, 1.0, 0.0)


def test_shock_satisfies_rankine_hugoniot_and_lax() -> None:
    rng = np.random.default_rng(20261)
    for _ in range(200):
        gamma = float(rng.uniform(0.3, 3.0))
        rho_l, rho_r = (float(a) for a in rng.uniform(0.05, 1.0, 2))
        v_l = float(rng.uniform(0.05, 1.0))
        v_r = float(rng.uniform(0.0, 0.98) * v_l)                 # braking: Case 1
        data = (rho_l, v_l, rho_r, v_r, gamma)
        assert an.aw_rascle_case(*data) == 1
        rho_0, v_0 = an.aw_rascle_middle_state(*data)
        s = an.aw_rascle_waves(*data)["shock"]
        # the middle state lies on w = w(left) and on v = v_right
        assert v_0 == v_r and v_0 + rho_0 ** gamma == pytest.approx(v_l + rho_l ** gamma, rel=1e-12)
        # Eq. 2.24: the jumps of the two fluxes are s times the jumps of rho and y = rho (v + p)
        y_l, y_0 = rho_l * (v_l + rho_l ** gamma), rho_0 * (v_0 + rho_0 ** gamma)
        assert rho_0 * v_0 - rho_l * v_l == pytest.approx(s * (rho_0 - rho_l), abs=1e-12)
        assert y_0 * v_0 - y_l * v_l == pytest.approx(s * (y_0 - y_l), abs=1e-12)
        # Eq. 2.28 (Lax): lambda_1(right of the shock) < s < lambda_1(left of it), and s < lambda_2
        lam_left = an.aw_rascle_eigenvalues(rho_l, v_l, gamma)[0]
        lam_mid, v_mid = an.aw_rascle_eigenvalues(rho_0, v_0, gamma)
        assert lam_mid < s < lam_left and s < v_mid
        assert rho_0 > rho_l                                      # Eq. 2.29: braking compresses


@pytest.mark.parametrize("data", ALL_CASES)
def test_exact_solution_is_a_weak_solution(data: tuple[float, float, float, float, float]) -> None:
    """A solution Y(x/t) of dY/dt + dF(Y)/dx = 0 in the weak sense satisfies,
    for any a < b, integral of Y over [a, b] = [xi Y - F(Y)] from a to b (the
    conservation of Y in the wedge a t < x < b t).  This uses the equations
    (Eq. 2.10) alone and holds across fans, shocks and contact
    discontinuities; it fails for a wrong wave speed or a wrong middle state.
    """
    gamma = data[4]

    def y_and_fluxes(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rho, v = an.aw_rascle_riemann(*data, xi)
        v = np.nan_to_num(v)
        y = rho * (v + rho ** gamma)
        return rho, y, rho * v, y * v

    n = 600_000
    for a, b in ((-4.0, 3.0), (-0.11, 0.07), (0.013, 2.0)):
        h = (b - a) / n
        rho, y, _, _ = y_and_fluxes(a + (np.arange(n) + 0.5) * h)
        ends = np.array([a, b])
        rho_e, y_e, f_rho, f_y = y_and_fluxes(ends)
        # midpoint rule: exact to O(h^2) where smooth, off by at most (jump * h) at each of the
        # (at most two) discontinuities; jumps are below 2 for these data
        tol = 4.0 * h + 1e-9
        assert rho.sum() * h == pytest.approx(float(np.diff(ends * rho_e - f_rho)[0]), abs=tol)
        assert y.sum() * h == pytest.approx(float(np.diff(ends * y_e - f_y)[0]), abs=tol)


def test_no_wave_is_faster_than_the_cars() -> None:
    """Principles B and C of the source, and the bounds of Eq. 4.4."""
    rng = np.random.default_rng(20262)
    xi = np.linspace(-6.0, 3.0, 4001)
    for i in range(300):
        gamma = float(rng.uniform(0.3, 3.0))
        rho_l, rho_r = (float(a) for a in rng.uniform(0.0, 1.0, 2))
        if i % 10 == 0:
            rho_r = 0.0
        if i % 10 == 1:
            rho_l = 0.0
        v_l, v_r = (float(a) for a in rng.uniform(0.0, 1.5, 2))
        data = (rho_l, v_l, rho_r, v_r, gamma)
        rho, v = an.aw_rascle_riemann(*data, xi)
        full = rho > 0.0
        bounds = an.aw_rascle_invariant_region(*data)
        # Principle B and Eq. 4.4
        assert np.all(rho >= 0.0) and np.all(rho <= bounds["largest_density"] * (1 + 1e-12))
        assert np.all(v[full] >= 0.0) and np.all(v[full] <= bounds["largest_velocity"] * (1 + 1e-12))
        assert not np.isnan(v[full]).any() and np.isnan(v[~full]).all()
        # Principle C: where the solution changes with x/t (inside a fan) the wave speed x/t is at
        # most the velocity of the cars there; a shock is slower than the cars on both sides of it
        waves = an.aw_rascle_waves(*data)
        if not math.isnan(waves["fan_tail"]):
            fan = (xi > waves["fan_tail"]) & (xi < waves["fan_head"]) & full
            assert np.all(xi[fan] <= v[fan] + 1e-12)
            assert waves["fan_head"] <= (v_r if rho_r > 0.0 else math.inf) + 1e-12
        if not math.isnan(waves["shock"]):
            assert waves["shock"] <= min(v_l, v_r)
        # every wave of the first family is slower than the contact discontinuity that follows it
        # and the solution is the data far behind and far ahead
        assert rho[0] == rho_l and rho[-1] == rho_r


def test_sensitivity_near_the_vacuum_of_section_4() -> None:
    """Sec. 4, the perturbations of Case 4 (a state next to an empty road):
    a few cars put on the empty road change nothing if they are fast (v), but
    change the whole solution if they are slow ((vi) and (vii))."""
    rho_l, v_l, gamma = 0.5, 0.3, 1.0                     # w(left) = 0.8, fan from -0.2 to 0.8
    xi = -1.0 + (np.arange(400_000) + 0.5) * (3.0 / 400_000)
    h = 3.0 / 400_000
    empty, _ = an.aw_rascle_riemann(rho_l, v_l, 0.0, 0.0, gamma, xi)

    def distance(eps: float, v_r: float) -> float:
        rho, _ = an.aw_rascle_riemann(rho_l, v_l, eps, v_r, gamma, xi)
        return float(np.abs(rho - empty).sum() * h)

    for eps in (1e-3, 1e-6, 1e-9):
        # (v) v_right > w(left): the same fan, then the vacuum, then the few cars (Case 3)
        assert an.aw_rascle_case(rho_l, v_l, eps, 0.9, gamma) == 3
        assert distance(eps, 0.9) <= 1.1 * eps * 3.0
        # (vi) with v_right = v_left: the fan disappears altogether; the density differs from the
        # unperturbed one by the integral of |0.5 - (0.8 - x)/2| over (-0.2, 0.3) plus that of
        # (0.8 - x)/2 over (0.3, 0.8), that is 0.0625 + 0.0625, however few the cars are
        waves = an.aw_rascle_waves(rho_l, v_l, eps, v_l, gamma)
        assert math.isnan(waves["shock"]) and waves["contact"] == v_l
        assert an.aw_rascle_middle_state(rho_l, v_l, eps, v_l, gamma) == pytest.approx((rho_l, v_l), abs=1e-15)
        assert distance(eps, v_l) == pytest.approx(0.125, abs=2.0 * eps + 1e-5)
        # (vii) v_right < v_left: a shock to a state denser than the left state (rho_0 = 0.8 - 0.1)
        assert an.aw_rascle_case(rho_l, v_l, eps, 0.1, gamma) == 1
        assert an.aw_rascle_middle_state(rho_l, v_l, eps, 0.1, gamma) == pytest.approx((0.7, 0.1), abs=1e-14)
    # (vi) in general: a fan to the middle state p_0 = w(left) - v_right, then a contact discontinuity
    assert an.aw_rascle_middle_state(rho_l, v_l, 1e-6, 0.5, gamma) == pytest.approx((0.3, 0.5), abs=1e-14)
    # the drawback named in Sec. 5: into an empty road the first car reaches v_left + p(rho_left)
    assert an.aw_rascle_waves(rho_l, v_l, 0.0, 0.0, gamma)["fan_head"] == pytest.approx(0.8, abs=1e-15)


def test_godunov_step_by_hand() -> None:
    # fluxes through x = 0 of single Riemann problems, gamma = 1
    # shock moving backwards (Case 1 above): the middle state (0.7, 0.2) sits at x = 0
    cars, momentum = an.aw_rascle_godunov_flux(0.4, 0.5, 0.6, 0.2, 1.0)
    assert (float(cars), float(momentum)) == pytest.approx((0.14, 0.14 * 0.9), abs=1e-15)
    # shock moving forwards: left (0.1, 0.5), right v = 0.4: rho_0 = 0.2, s = (0.08 - 0.05) / 0.1 = 0.3
    cars, momentum = an.aw_rascle_godunov_flux(0.1, 0.5, 0.6, 0.4, 1.0)
    assert (float(cars), float(momentum)) == pytest.approx((0.05, 0.05 * 0.6), abs=1e-15)
    # a fan that spans x = 0: left (0.6, 0.2), w = 0.8, fan from -0.4 to 0.2; at x = 0 rho = 0.4, v = 0.4
    cars, momentum = an.aw_rascle_godunov_flux(0.6, 0.2, 0.3, 0.5, 1.0)
    assert (float(cars), float(momentum)) == pytest.approx((0.16, 0.16 * 0.8), abs=1e-15)
    # a fan that moves forwards altogether: left (0.2, 0.5), fan tail 0.3 > 0: the left state crosses
    cars, momentum = an.aw_rascle_godunov_flux(0.2, 0.5, 0.0, 0.0, 1.0)
    assert (float(cars), float(momentum)) == pytest.approx((0.1, 0.1 * 0.7), abs=1e-15)
    # an empty road behind, or cars ahead that stand still: nothing crosses
    assert [float(a) for a in an.aw_rascle_godunov_flux(0.0, 0.0, 0.5, 0.3, 1.0)] == [0.0, 0.0]
    assert [float(a) for a in an.aw_rascle_godunov_flux(0.3, 0.0, 0.5, 0.0, 1.0)] == [0.0, 0.0]

    # one step on four cells, two in the state (0.4, 0.5) and two in (0.6, 0.2), time step over cell
    # width 0.5.  Fluxes of cars at the five cell boundaries: 0.2, 0.2, 0.14, 0.12, 0.12; of y:
    # 0.18, 0.18, 0.126, 0.096, 0.096 (w = 0.9 behind the jump, 0.8 ahead).
    rho = np.array([0.4, 0.4, 0.6, 0.6])
    y = rho * (np.array([0.5, 0.5, 0.2, 0.2]) + rho)
    new_rho, new_y = godunov_step(rho, y, (0.4, 0.5), (0.6, 0.2), 1.0, 0.5, 0.0)
    assert new_rho == pytest.approx([0.4, 0.43, 0.61, 0.6], abs=1e-15)
    assert new_y == pytest.approx([0.36, 0.387, 0.495, 0.48], abs=1e-15)
    # velocities y / rho - rho: 0.387 / 0.43 - 0.43 = 0.47 and 0.495 / 0.61 - 0.61
    assert velocities(new_rho, new_y, 1.0, 0.0) == pytest.approx([0.5, 0.47, 0.495 / 0.61 - 0.61, 0.2], abs=1e-14)
    # an empty cell has no velocity and lets nothing out
    assert math.isnan(velocities(np.array([0.0, 0.5]), np.array([0.0, 0.4]), 1.0, 0.0)[0])
    new_rho, _ = godunov_step(np.array([0.0, 0.5]), np.array([0.0, 0.4]), (0.0, 0.0), (0.5, 0.3), 1.0, 0.5, 0.0)
    assert new_rho == pytest.approx([0.0, 0.5 - 0.5 * 0.15], abs=1e-15)


@pytest.mark.parametrize("data", ALL_CASES)
def test_engine_converges_to_the_exact_solution(data: tuple[float, float, float, float, float]) -> None:
    errors = [unde.simulate(MODEL, params=_params(data, n)).scalars["density_error"] for n in (100, 400, 1600)]
    # the distance from the exact solution falls with every refinement, and by more than half over a
    # sixteenfold one (order above 1/4; observed orders are between 0.4 and 1, see the module docstring)
    assert errors[0] > errors[1] > errors[2] > 0.0
    assert errors[2] < 0.5 * errors[0]
    # with 1600 cells the mean distance is below 1 % of the larger density of the data
    assert errors[2] < 0.01 * max(data[0], data[2])


@pytest.mark.parametrize("data", ALL_CASES)
def test_engine_conserves_cars_and_stays_in_the_invariant_region(
        data: tuple[float, float, float, float, float]) -> None:
    rho_l, v_l, rho_r, v_r, gamma = data
    out = unde.simulate(MODEL, params=_params(data, 300))
    s = out.scalars
    assert out.stop_reason == "absorbed" and len(out.t) == 151 and s["case"] == an.aw_rascle_case(*data)
    # the run ends before the ends of the road are felt (the outermost cells are reached in the last
    # step at the earliest): the cars on the road change only by the flows of the data at the two ends
    cars = out.series["cars on the road"]
    assert cars[0] == pytest.approx(0.5 * (rho_l + rho_r), abs=1e-14)
    assert cars == pytest.approx(cars[0] + out.t * (rho_l * v_l - rho_r * v_r), abs=1e-13)
    assert abs(s["cars_unaccounted"]) < 1e-13
    # Eq. 4.4, at every step
    bounds = an.aw_rascle_invariant_region(*data)
    assert (s["density_bound"], s["velocity_bound"]) == (bounds["largest_density"], bounds["largest_velocity"])
    assert np.all(out.series["largest density"] <= bounds["largest_density"] * (1 + 1e-12))
    assert np.all(out.series["largest velocity"] <= bounds["largest_velocity"] * (1 + 1e-12))
    assert np.all(out.series["smallest velocity"] >= 0.0)
    # w = v + p(rho) of every cell stays between its two values in the data (it is carried by the cars)
    rho, v = out.node["density"], out.node["velocity"]
    full = ~np.isnan(v)
    w = v[full] + rho[full] ** gamma
    w_data = [vv + rr ** gamma for rr, vv in ((rho_l, v_l), (rho_r, v_r)) if rr > 0.0]
    assert w.min() >= min(w_data) * (1 - 1e-9) and w.max() <= max(w_data) * (1 + 1e-9)
    assert np.all(rho >= 0.0)


def test_engine_plateau_and_wave_positions() -> None:
    n = 1600
    out = unde.simulate(MODEL, params=_params(CASE_1, n))
    t = out.scalars["time"]
    x, rho, v = out.node["position"], out.node["density"], out.node["velocity"]
    # largest wave speed max(1, gamma) v_m = 0.9; time step 0.8 / (0.9 n); n / 2 steps
    assert t == pytest.approx(0.8 / (2 * 0.9), rel=1e-12)
    shock, contact = -0.2 * t, 0.2 * t
    # the middle half of the stretch between the two fronts holds the middle state (0.7, 0.2)
    # (observed deviation 1.4e-4)
    inner = (x > shock + 0.25 * (contact - shock)) & (x < contact - 0.25 * (contact - shock))
    assert inner.sum() > 100
    assert np.abs(rho[inner] - 0.7).max() < 1e-3 and np.abs(v[inner] - 0.2).max() < 1e-3
    # the shock is where the density passes the mean of 0.4 and 0.7, the contact discontinuity where
    # it passes the mean of 0.7 and 0.6: within 3 and 5 cells of their exact positions (observed
    # 0.7 and 1.3 cells)
    at_shock = x[np.argmax(rho > 0.55)]
    at_contact = x[np.argmax((rho < 0.65) & (x > 0.0))]
    assert abs(at_shock - shock) < 3.0 / n and abs(at_contact - contact) < 5.0 / n
    # behind the shock and ahead of the contact discontinuity the data are untouched
    assert np.all(rho[x < shock - 0.02] == 0.4) and np.all(rho[x > contact + 0.05] == pytest.approx(0.6, abs=1e-9))
    # the node values carry the exact solution
    exact, exact_v = an.aw_rascle_riemann(*CASE_1, x / t)
    assert np.array_equal(out.node["exact_density"], exact) and np.array_equal(out.node["exact_velocity"], exact_v)
    assert out.scalars["density_error"] == pytest.approx(float(np.abs(rho - exact).sum() / n), rel=1e-12)
