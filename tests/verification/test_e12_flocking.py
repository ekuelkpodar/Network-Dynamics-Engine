"""Verification of Cucker-Smale flocking (PM-118) against Cucker & Smale,
'Emergent Behavior in Flocks', IEEE Trans. Automatic Control 52(5), 852-862
(2007).  Equation, theorem and example numbers are that paper's.  The paper has
no simulation; the checks are its equations written out independently, exact
solutions of small cases, its theorems and its Example 1."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from unde import analytic, simulate
from unde.engines.e12_flock import flock_rates, flock_spread

Arr = NDArray[np.float64]


def _laplacian(x: Arr, k_c: float, sigma: float, beta: float) -> Arr:
    """L_x = D_x - A_x with the entries of Eqs. 2-3, built with a double loop."""
    k = x.shape[0]
    a = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            if i != j:
                a[i, j] = k_c / (sigma ** 2 + float(np.sum((x[i] - x[j]) ** 2))) ** beta
    return np.diag(a.sum(axis=1)) - a


def _start(x: Arr, v: Arr) -> list[float]:
    return [*x.ravel().tolist(), *v.ravel().tolist()]


def _pair(x0: float, v0: float) -> list[float]:
    """Two birds on the first axis: one at x0 moving at v0, one resting at the origin."""
    return _start(np.array([[x0, 0.0, 0.0], [0.0, 0.0, 0.0]]), np.array([[v0, 0.0, 0.0], [0.0, 0.0, 0.0]]))


def test_rates_are_the_laplacian_of_eqs_2_to_5() -> None:
    rng = np.random.default_rng(7)
    x, v = rng.normal(0, 2, (7, 3)), rng.normal(0, 1, (7, 3))
    out = np.empty((7, 3))
    flock_rates(x, v, 1.3, 0.8 ** 2, 0.7, out)
    assert out == pytest.approx(-_laplacian(x, 1.3, 0.8, 0.7) @ v, abs=1e-13)


def test_one_step_of_the_map_is_eq_4() -> None:
    """x(t+1) = x(t) + dt v(t) and v(t+1) = (Id - L_x(t)) v(t)."""
    rng = np.random.default_rng(3)
    x, v = rng.normal(0, 2, (5, 3)), rng.normal(0, 1, (5, 3))
    for steps in (1, 2):
        run = simulate("PM-118", initial=_start(x, v), time="discrete", K=0.05, sigma=1.5, beta=0.6,
                       time_step=0.3, max_steps=steps)
        want_x, want_v = x.copy(), v.copy()
        for _ in range(steps):
            want_x, want_v = (want_x + 0.3 * want_v,
                              (np.eye(5) - _laplacian(want_x, 0.05, 1.5, 0.6)) @ want_v)
        got_x = np.column_stack([run.node[c] for c in "xyz"])
        got_v = np.column_stack([run.node["v" + c] for c in "xyz"])
        assert got_x == pytest.approx(want_x, abs=1e-13)
        assert got_v == pytest.approx(want_v, abs=1e-13)


@pytest.mark.parametrize("time", ["continuous", "discrete"])
def test_mean_velocity_is_conserved(time: str) -> None:
    """The weights are symmetric, so the sum of the velocity changes is zero."""
    run = simulate("PM-118", initial=12, seed=5, time=time, K=1.0 if time == "continuous" else 0.02,
                   max_steps=400)
    assert run.scalars["mean_velocity_drift"] < 1e-13
    assert run.scalars["flock_speed"] > 0.01


@pytest.mark.parametrize(("beta", "x0", "v0"), [(0.5, 1.0, 3.0), (0.5, 0.0, 1.0), (1.0, 0.5, 1.2),
                                                (1.0, 2.0, 0.4)])
def test_two_birds_on_a_line_exact_final_separation(beta: float, x0: float, v0: float) -> None:
    """Two birds on a line: dv/dx = -2K / (sigma^2 + x^2)^beta can be integrated,
    which gives the separation at which they come to relative rest."""
    k_c, sigma = 0.8, 1.3
    want = analytic.flock_pair_final_separation(x0, v0, k_c, sigma, beta)
    run = simulate("PM-118", initial=_pair(x0, v0), K=k_c, sigma=sigma, beta=beta, time_step=0.02,
                   max_steps=20_000)
    assert run.scalars["velocity_spread_ratio"] < 1e-16
    assert run.scalars["largest_distance"] == pytest.approx(want, rel=1e-7)
    assert want > x0


def test_two_birds_fly_apart_above_the_exact_threshold() -> None:
    """beta = 1: the birds settle only if v0 < (2K / sigma)(pi/2 - atan(x0 / sigma)).
    Above that their relative speed tends to v0 minus that value, and at every
    moment v = v0 - (2K / sigma)(atan(x / sigma) - atan(x0 / sigma))."""
    k_c, sigma, x0 = 1.0, 1.0, 1.0
    threshold = 2 * k_c / sigma * (math.pi / 2 - math.atan(x0 / sigma))
    assert threshold == pytest.approx(math.pi / 2)
    assert math.isinf(analytic.flock_pair_final_separation(x0, 1.8, k_c, sigma, 1.0))
    assert math.isfinite(analytic.flock_pair_final_separation(x0, 1.5, k_c, sigma, 1.0))
    for steps in (500, 2000, 10_000):
        run = simulate("PM-118", initial=_pair(x0, 1.8), K=k_c, sigma=sigma, beta=1.0, time_step=0.01,
                       max_steps=steps)
        x = float(run.node["x"][0] - run.node["x"][1])
        v = float(run.node["vx"][0] - run.node["vx"][1])
        assert v == pytest.approx(1.8 - 2 * k_c / sigma * (math.atan(x / sigma) - math.atan(x0 / sigma)),
                                  abs=1e-9)
        assert v > 1.8 - threshold > 0.2
    assert x > 20.0


@pytest.mark.parametrize("beta", [0.0, 0.25, 0.4, 0.5])
def test_theorem_2_bounds_hold(beta: float) -> None:
    """Theorem 2: for beta < 1/2 always, and for beta = 1/2 when
    Lambda0 < (nu K)^2 / 8, the position spread stays below B0 and the velocity
    spread below Lambda0 exp(-nu K t / (sigma^2 + B0)^beta) (Eq. 12), so the
    birds end with one velocity (Theorem 1).  For beta = 0 all weights equal K
    and Lambda(t) = Lambda0 exp(-2 k K t) exactly."""
    k, k_c, sigma, h = 10, 0.6, 1.0, 0.01
    speed = 2e-4 if beta == 0.5 else 0.5
    run = simulate("PM-118", initial=k, seed=11, K=k_c, sigma=sigma, beta=beta, time_step=h,
                   start_spread=4.0, start_speed=speed, max_steps=3000)
    lam, gam = run.series["velocity spread"], run.series["position spread"]
    t = run.t * h
    bound = analytic.flock_position_bound(gam[0], lam[0], k, k_c, sigma, beta)
    rate = analytic.flock_velocity_decay_rate(bound, k, k_c, sigma, beta)
    assert math.isfinite(bound) and rate > 0
    assert np.all(gam <= bound)
    assert np.all(lam <= lam[0] * np.exp(-rate * t) * (1 + 1e-12))
    assert lam[-1] < 1e-20 * lam[0]
    assert abs(gam[-1] - gam[-500]) < 1e-9 * gam[-1]  # the flock keeps its shape
    if beta == 0.0:
        # the integrator's error per step is about (k K h)^5 / 120 = 6.5e-9 of each velocity
        early = t <= 0.5
        assert lam[early] == pytest.approx(lam[0] * np.exp(-2 * k * k_c * t[early]), rel=1e-6)


def test_theorem_2_says_nothing_outside_its_conditions() -> None:
    assert math.isinf(analytic.flock_position_bound(10.0, 1.0, 10, 0.6, 1.0, 0.5))
    assert math.isinf(analytic.flock_position_bound(10.0, 1.0, 10, 0.6, 1.0, 0.8))
    assert math.isfinite(analytic.flock_position_bound(1.0, 1e-9, 10, 0.6, 1.0, 0.8))


def test_integration_converges_at_fourth_order() -> None:
    rng = np.random.default_rng(2)
    start = _start(rng.normal(0, 1.5, (6, 3)), rng.normal(0, 1, (6, 3)))

    def end(steps: int) -> Arr:
        run = simulate("PM-118", initial=start, K=0.7, beta=0.8, time_step=1.0 / steps, max_steps=steps)
        return np.concatenate([run.node[c] for c in ("x", "y", "z", "vx", "vy", "vz")])

    exact = end(640)
    coarse, fine = np.abs(end(20) - exact).max(), np.abs(end(40) - exact).max()
    assert 12.0 < coarse / fine < 20.0


@pytest.mark.parametrize(("beta", "k_c", "sigma"), [(1.0, 2.0, 1.0), (0.5, 3.0, 1.0), (2.0, 1.5, 0.5)])
def test_example_1_period_two(beta: float, k_c: float, sigma: float) -> None:
    """Example 1: two birds on a line at (-g, g) with velocities (2g, -2g) and
    dt = 1, with the weight between them equal to 1, swap places and velocities
    in every step of the map: the velocities never converge."""
    g = analytic.flock_period_two_half_distance(k_c, sigma, beta)
    assert k_c / (sigma ** 2 + (2 * g) ** 2) ** beta == pytest.approx(1.0, abs=1e-14)
    x = np.array([[-g, 0.0, 0.0], [g, 0.0, 0.0]])
    v = np.array([[2 * g, 0.0, 0.0], [-2 * g, 0.0, 0.0]])
    assert k_c > analytic.flock_discrete_coupling_limit(2, sigma, beta)  # Theorem 3 does not apply
    for steps in (1, 2, 7, 8):
        run = simulate("PM-118", initial=_start(x, v), time="discrete", K=k_c, sigma=sigma, beta=beta,
                       time_step=1.0, max_steps=steps)
        sign = -1.0 if steps % 2 else 1.0
        # the orbit does not attract: a rounding error of 1e-16 in the weight grows from step to
        # step, so the comparison allows 1e-9 after eight steps
        assert run.node["x"] == pytest.approx(sign * x[:, 0], abs=1e-9)
        assert run.node["vx"] == pytest.approx(sign * v[:, 0], abs=1e-9)
        assert run.series["velocity spread"] == pytest.approx(16 * g * g, rel=1e-9)


def test_example_1_as_printed_does_not_have_weight_one() -> None:
    """The source prints g = (K^(1/beta) - sigma^2) / 2.  For K = 3, beta = 1,
    sigma = 1 that is g = 1, the two birds are 2 apart and the weight of Eq. 3 is
    3 / (1 + 4) = 0.6, not 1: the velocity difference shrinks by the factor
    1 - 2 * 0.6 in the first step instead of changing sign only."""
    g = (3.0 ** 1.0 - 1.0) / 2.0
    x = np.array([[-g, 0.0, 0.0], [g, 0.0, 0.0]])
    v = np.array([[2 * g, 0.0, 0.0], [-2 * g, 0.0, 0.0]])
    run = simulate("PM-118", initial=_start(x, v), time="discrete", K=3.0, sigma=1.0, beta=1.0,
                   time_step=1.0, max_steps=1)
    assert run.node["vx"] == pytest.approx((1 - 2 * 0.6) * v[:, 0], abs=1e-14)
    assert analytic.flock_period_two_half_distance(3.0, 1.0, 1.0) == pytest.approx(math.sqrt(2) / 2)


@pytest.mark.parametrize("beta", [0.0, 0.25])
def test_map_converges_under_theorem_3(beta: float) -> None:
    """Theorem 3 i): with K < sigma^(2 beta) / ((k - 1) sqrt(k)) and beta < 1/2
    the velocities of the map converge from any start, and their spread never
    grows (Proposition 6).  For beta = 0 every weight is K and
    Lambda(t) = Lambda0 (1 - k K)^(2t) exactly."""
    k, sigma = 8, 1.2
    k_c = 0.9 * analytic.flock_discrete_coupling_limit(k, sigma, beta)
    run = simulate("PM-118", initial=k, seed=4, time="discrete", K=k_c, sigma=sigma, beta=beta,
                   time_step=0.5, start_spread=3.0, max_steps=1500)
    lam = run.series["velocity spread"]
    above_rounding = lam[:-1] > 1e-25 * lam[0]
    assert np.all(np.diff(lam)[above_rounding] < 0)
    assert lam[-1] < 1e-20 * lam[0]
    if beta == 0.0:
        steps = np.arange(40)
        assert lam[:40] == pytest.approx(lam[0] * (1 - k * k_c) ** (2 * steps), rel=1e-9)


def test_spread_is_the_sum_over_pairs() -> None:
    rng = np.random.default_rng(1)
    u = rng.normal(size=(6, 3))
    pairs = sum(float(np.sum((u[i] - u[j]) ** 2)) for i in range(6) for j in range(6) if i != j)
    assert flock_spread(u) == pytest.approx(0.5 * pairs, rel=1e-13)
