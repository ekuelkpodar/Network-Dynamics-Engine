"""Verification of swarmalators (PM-184) against O'Keeffe, Hong, Strogatz,
'Oscillators that sync and swarm', Nature Communications 8, 1504 (2017), read
as arXiv:1701.05670v2.  Equation and figure numbers are that paper's; the model
is its Eqs. 3-4 with A = B = 1 and v = ω = 0."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from unde import analytic, simulate
from unde.engines.e12_swarm import swarmalator_rates

Arr = NDArray[np.float64]


def _eqs_3_4(x: Arr, y: Arr, theta: Arr, j: float, k: float, linear: bool) -> tuple[Arr, Arr, Arr]:
    """Eqs. 3 and 4 written out with a double loop, independently of the engine."""
    n = x.size
    dx, dy, dth = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        for m in range(n):
            if m == i:
                continue
            sep = np.array([x[m] - x[i], y[m] - y[i]])
            dist = float(np.linalg.norm(sep))
            attract = sep if linear else sep / dist
            v = attract * (1 + j * math.cos(theta[m] - theta[i])) - sep / dist ** 2
            dx[i] += v[0] / n
            dy[i] += v[1] / n
            dth[i] += k / n * math.sin(theta[m] - theta[i]) / dist
    return dx, dy, dth


@pytest.mark.parametrize("linear", [False, True])
def test_rates_are_eqs_3_and_4(linear: bool) -> None:
    rng = np.random.default_rng(4)
    n = 9
    x, y, theta = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n), rng.uniform(-math.pi, math.pi, n)
    out = np.empty((3, n))
    swarmalator_rates(x, y, theta, 0.7, -0.4, linear, out[0], out[1], out[2])
    for got, want in zip(out, _eqs_3_4(x, y, theta, 0.7, -0.4, linear), strict=True):
        assert got == pytest.approx(want, abs=1e-13)


def _two(sep: float, dphase: float) -> list[float]:
    """Two units on the x axis, ``sep`` apart, with phases 0 and ``dphase``."""
    return [-sep / 2, sep / 2, 0.0, 0.0, 0.0, dphase]


@pytest.mark.parametrize(("j", "dphase", "sep"), [(0.5, 1.0, 2.0), (1.0, 0.3, 0.2), (-0.8, 0.5, 1.0),
                                                 (1.0, 2.5, 3.0)])
def test_two_units_with_frozen_phases_exact_solution(j: float, dphase: float, sep: float) -> None:
    """N = 2, K = 0: the phases do not change and the separation r obeys
    dr/dt = -a + 1/r with a = 1 + J cos(Δθ) (Eq. 3; each unit gets half of the
    pair force).  Its solution is implicit,
    t = -(r - r0)/a - ln[(1 - a r)/(1 - a r0)] / a², and r tends to 1/a.
    Heun's method with step 0.01 over 4 time units is accurate to better than
    1e-4 here (its error falls fourfold when the step is halved)."""
    a = 1 + j * math.cos(dphase)

    def exact(t: float) -> float:
        def g(r: float) -> float:
            return -(r - sep) / a - math.log((1 - a * r) / (1 - a * sep)) / a ** 2 - t
        lo, hi = sorted((sep, 1 / a))
        edge = 1e-13 * (hi - lo)
        return float(brentq(g, lo + edge if sep > 1 / a else lo, hi if sep > 1 / a else hi - edge,
                            xtol=1e-14))

    errors = []
    for dt in (0.02, 0.01):
        run = simulate("PM-184", None, J=j, K=0.0, time_step=dt, initial=_two(sep, dphase),
                       max_steps=round(4.0 / dt))
        r = float(np.hypot(run.node["x"][1] - run.node["x"][0], run.node["y"][1] - run.node["y"][0]))
        errors.append(abs(r - exact(4.0)))
        assert run.node["phase"].tolist() == pytest.approx([0.0, dphase], abs=1e-15)
        assert run.node["y"].tolist() == [0.0, 0.0]
    assert errors[1] < 1e-4
    assert errors[1] < 0.35 * errors[0] or errors[0] < 1e-9
    # left long enough (30 relaxation times 1/a²), the pair rests 1/a apart
    rest = simulate("PM-184", None, J=j, K=0.0, time_step=0.05, initial=_two(sep, dphase),
                    max_steps=math.ceil(30 / a ** 2 / 0.05))
    assert rest.node["x"][1] - rest.node["x"][0] == pytest.approx(1 / a, abs=1e-9)


@pytest.mark.parametrize(("j", "k"), [(0.5, 1.0), (1.0, -0.75), (0.2, -2.0)])
def test_two_units_against_the_reduced_pair_of_equations(j: float, k: float) -> None:
    """N = 2 with phase coupling: for the separation r and the phase difference
    Δ, Eqs. 3-4 give dr/dt = -(1 + J cos Δ) + 1/r and dΔ/dt = -K sin(Δ)/r.
    Integrated here to high accuracy and compared after 5 time units."""
    sep, dphase = 1.6, 1.2
    sol = solve_ivp(lambda t, u: [-(1 + j * math.cos(u[1])) + 1 / u[0], -k * math.sin(u[1]) / u[0]],
                    (0.0, 5.0), [sep, dphase], method="DOP853", rtol=1e-12, atol=1e-14)
    run = simulate("PM-184", None, J=j, K=k, time_step=0.005, initial=_two(sep, dphase), max_steps=1000)
    assert run.scalars["time"] == pytest.approx(5.0)
    assert run.node["x"][1] - run.node["x"][0] == pytest.approx(sol.y[0, -1], abs=1e-5)
    assert run.node["phase_change"][1] - run.node["phase_change"][0] + dphase == pytest.approx(
        sol.y[1, -1], abs=1e-5)


@pytest.mark.parametrize("attraction", ["unit", "linear"])
def test_centre_of_mass_and_mean_phase_do_not_move(attraction: str) -> None:
    """Summing Eq. 3 and Eq. 4 over the units: every pair contributes opposite
    amounts, so the centre of mass and the mean phase are constant (the source
    notes the conserved mean phase under 'Active phase wave')."""
    start = simulate("PM-184", None, J=1.0, K=-0.75, attraction=attraction, initial=60, seed=3, max_steps=1)
    end = simulate("PM-184", None, J=1.0, K=-0.75, attraction=attraction, initial=60, seed=3, max_steps=400)
    for run in (start, end):
        assert run.scalars["n_units"] == 60
    # positions and phases one step in, and 400 steps in
    for key in ("x", "y"):
        assert end.node[key].mean() == pytest.approx(start.node[key].mean(), abs=1e-13)
    assert end.node["phase_change"].mean() == pytest.approx(0.0, abs=1e-13)
    assert start.node["phase_change"].mean() == pytest.approx(0.0, abs=1e-13)


def _radii(run: object) -> Arr:
    x, y = run.node["x"], run.node["y"]  # type: ignore[attr-defined]
    return np.asarray(np.hypot(x - x.mean(), y - y.mean()))


@pytest.mark.parametrize(("k", "state"), [(1.0, "sync"), (-2.0, "async")])
def test_disc_radius_with_linear_attraction_of_fig_3a(k: float, state: str) -> None:
    """Eqs. 7 and 8 and Fig. 3(a): with the linear attraction kernel 800 units
    come to rest in a disc of uniform density and radius (1 + J)^(-1/2) in the
    static sync state (K = 1) and 1 in the static async state (K = -2); J = 0.5.

    A uniform disc of radius R has mean distance from the centre 2R/3 and mean
    squared distance R²/2; both are compared to 1%.  The outermost unit sits
    inside the edge by about half the spacing between units, sqrt(π/N) R / 2,
    so the largest distance is compared to within one spacing."""
    j, n = 0.5, 800
    run = simulate("PM-184", None, J=j, K=k, attraction="linear", initial=n, seed=2, max_steps=1000)
    radius = analytic.swarmalator_disc_radius(j, state)
    assert radius == pytest.approx({"sync": 0.816496580927726, "async": 1.0}[state])
    rad = _radii(run)
    assert 1.5 * rad.mean() == pytest.approx(radius, rel=0.01)
    assert math.sqrt(2 * np.mean(rad ** 2)) == pytest.approx(radius, rel=0.01)
    spacing = math.sqrt(math.pi / n) * radius
    assert radius - spacing <= rad.max() <= radius
    assert run.scalars["radius"] == pytest.approx(rad.max())
    assert run.scalars["mean_speed"] < 1e-3  # static
    if state == "sync":
        assert run.scalars["phase_coherence"] == pytest.approx(1.0, abs=1e-6)
    else:
        # phases spread evenly: |mean exp(iθ)| of order N^(-1/2) or less, and no phase wave
        assert run.scalars["phase_coherence"] < 3 / math.sqrt(n)
        assert run.scalars["S"] < 3 / math.sqrt(n)


@pytest.mark.parametrize("j", [0.5, 1.0])
def test_static_phase_wave_annulus_of_fig_3b(j: float) -> None:
    """Eqs. 9-11 and Fig. 3(b): with K = 0 and the linear kernel the units
    form an annulus between R1 and R2 with density proportional to 1 - Γ_J/r,
    and the angle of a unit's position equals its phase up to a constant (S = 1).

    Inner and outer edge are compared to within one spacing between units,
    sqrt(area / N); the mean distance from the centre, which does not depend on
    the two units at the edges, is compared to 1% with the mean of the density
    of Eq. 9, ∫ r (r - Γ) dr / ∫ (r - Γ) dr."""
    n = 800
    run = simulate("PM-184", None, J=j, K=0.0, attraction="linear", initial=n, seed=2, max_steps=1000)
    r1, r2 = analytic.swarmalator_phase_wave_radii(j)
    rad = _radii(run)
    spacing = math.sqrt(math.pi * (r2 ** 2 - r1 ** 2) / n)
    assert abs(rad.min() - r1) <= spacing and abs(rad.max() - r2) <= spacing
    gamma = 2 * j * (r2 ** 3 - r1 ** 3) / (3 * j * (r2 ** 2 - r1 ** 2) + 12)
    mean = ((r2 ** 3 - r1 ** 3) / 3 - gamma * (r2 ** 2 - r1 ** 2) / 2) / (
        (r2 ** 2 - r1 ** 2) / 2 - gamma * (r2 - r1))
    assert rad.mean() == pytest.approx(mean, rel=0.01)
    assert run.scalars["S"] > 0.999
    assert run.scalars["phase_coherence"] < 3 / math.sqrt(n)
    # K = 0: no phase has changed
    assert np.all(run.node["phase_change"] == 0.0)


def test_phase_wave_radii_at_small_coupling() -> None:
    """Eqs. 10-11 as J → 0: the annulus closes into the disc of radius 1 of the
    phase-blind case (R1 → 0, R2 → 1), and both radii grow with J (Fig. 3(b))."""
    r1, r2 = analytic.swarmalator_phase_wave_radii(1e-4)
    assert r1 == pytest.approx(0.0, abs=1e-3) and r2 == pytest.approx(1.0, abs=1e-3)
    values = [analytic.swarmalator_phase_wave_radii(j) for j in (0.2, 0.4, 0.6, 0.8, 1.0)]
    assert all(a[0] < b[0] and a[1] < b[1] for a, b in itertools.pairwise(values))


@pytest.mark.parametrize(("j", "k", "state"), [(0.1, 1.0, "static sync"), (0.1, -1.0, "static async"),
                                              (1.0, 0.0, "static phase wave")])
def test_the_three_stationary_states_of_fig_2(j: float, k: float, state: str) -> None:
    """Fig. 2 (unit attraction kernel, 100 time units, the (J, K) of its three
    panels), here with 300 units: static sync is fully synchronised with no
    phase wave; static async has neither synchrony nor a phase wave; in the
    static phase wave the angle of position equals the phase (S = 1) and the
    phases are spread over the circle.  'Zero' for 300 units means at most
    3 N^(-1/2) = 0.17."""
    n = 300
    run = simulate("PM-184", None, J=j, K=k, initial=n, seed=1)
    assert run.stop_reason == "step-limit" and run.scalars["time"] == pytest.approx(100.0)
    zero = 3 / math.sqrt(n)
    coherence, s = run.scalars["phase_coherence"], run.scalars["S"]
    if state == "static sync":
        assert coherence > 0.999 and s < zero
    elif state == "static async":
        assert coherence < zero and s < zero
    else:
        assert coherence < zero and s > 0.99
    assert run.scalars["mean_speed"] < 0.01
