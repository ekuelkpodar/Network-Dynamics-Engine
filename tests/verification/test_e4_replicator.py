"""Verification of the replicator dynamics (PM-053) against Taylor and Jonker,
'Evolutionarily stable strategies and game dynamics', Math. Biosci. 40, 145
(1978).  Equation, section and page numbers below are that paper's."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from unde import analytic, simulate

Vec = NDArray[np.float64]


def _alpha_game(alpha: float) -> list[float]:
    """The second example of Sec. 3 (p. 151): rows (2, 1, 5), (5, alpha, 0), (1, 4, 3)."""
    return [2.0, 1.0, 5.0, 5.0, alpha, 0.0, 1.0, 4.0, 3.0]


def _cyclic_game(eps: float) -> list[float]:
    """The first example of Sec. 3 (p. 150): rows (-eps, 1, -1), (-1, -eps, 1), (1, -1, -eps)."""
    return [-eps, 1.0, -1.0, -1.0, -eps, 1.0, 1.0, -1.0, -eps]


def _shares(r: object, n: int) -> Vec:
    series = r.series  # type: ignore[attr-defined]
    return np.array([series[f"share_{i + 1}"] for i in range(n)]).T


def test_replicator_matches_independent_integration() -> None:
    """The engine against an independent integration of Eq. (2) for a linear
    game, ds_i/dt = s_i [(A s)_i - s A s], with a random 4 x 4 payoff matrix.

    The reference writes the right-hand side as plain loops over the matrix
    entries, in the shares themselves (the engine integrates their logarithms),
    and uses SciPy's LSODA (a multistep method, not the engine's Runge-Kutta).
    Compared: every share and the mean fitness at all 201 output times.  Both
    run at relative tolerance 1e-10 or tighter; 1e-7 leaves room for the growth
    of those errors over the run (measured difference: below 1e-9)."""
    rng = np.random.default_rng(11)
    n = 4
    a = rng.uniform(-2.0, 3.0, (n, n))
    s0 = rng.dirichlet(np.ones(n))

    def rhs(t: float, s: Vec) -> Vec:
        fitness = [sum(a[i, j] * s[j] for j in range(n)) for i in range(n)]
        mean = sum(s[i] * fitness[i] for i in range(n))
        return np.array([s[i] * (fitness[i] - mean) for i in range(n)])

    r = simulate("PM-053", payoff=a.ravel(), initial=s0, max_time=25.0)
    ref = solve_ivp(rhs, (0.0, 25.0), s0, method="LSODA", t_eval=r.t, rtol=1e-12, atol=1e-14)
    assert ref.success and r.t.size == 201 and r.stop_reason == "time-limit"
    got = _shares(r, n)
    assert np.max(np.abs(got - ref.y.T)) < 1e-7
    mean_ref = np.einsum("ti,ij,tj->t", ref.y.T, a, ref.y.T)
    assert np.max(np.abs(r.series["mean_fitness"] - mean_ref)) < 1e-7
    # the state space is invariant (remark after Eq. 4): shares stay in it
    assert np.max(np.abs(got.sum(axis=1) - 1.0)) < 1e-12 and got.min() > 0
    # the trajectory is not trivial
    assert np.abs(got[-1] - got[0]).max() > 0.1


@pytest.mark.parametrize(("advantage", "share_0"), [(0.8, 0.02), (-1.5, 0.9), (0.0, 0.3)])
def test_replicator_two_strategies_closed_form(advantage: float, share_0: float) -> None:
    """Two strategies whose fitnesses differ by a constant d whatever the mix
    (payoff rows (a, a) and (b, b), d = a - b).  Eq. (2) is then
    ds/dt = d s (1 - s), solved by s(t) = s0 e^{dt} / (1 - s0 + s0 e^{dt}).
    The engine must reproduce it to integration accuracy at every output time."""
    b = 0.5
    r = simulate("PM-053", payoff=[b + advantage, b + advantage, b, b],
                 initial=[share_0, 1.0 - share_0], max_time=12.0)
    want = analytic.replicator_constant_advantage(r.t, share_0, advantage)
    assert np.max(np.abs(r.series["share_1"] - want)) < 1e-9
    assert np.max(np.abs(r.series["share_2"] - (1.0 - want))) < 1e-9
    # mean fitness is b + d s
    assert np.max(np.abs(r.series["mean_fitness"] - (b + advantage * want))) < 1e-9


def test_replicator_taylor_jonker_equilibria() -> None:
    """The numbers the paper prints for its second example (pp. 151-153).

    * alpha = 1: the equilibrium is p = (15, 11, 9)/35 with A p = (86, 86, 86)/35,
      and A q = (53, 107, 86)/35 for q = (18, 17, 0)/35.
    * In the perturbed state (1 - e) p + e q: F(p|.) = 86/35 - 0.22 e and
      F(q|.) = 86/35 - 0.19 e.
    * An interior equilibrium exists for -8 < alpha < 8.5 and runs from
      (3, 1, 0)/4 to (0, 2, 3)/5.
    * It is an ESS if and only if alpha < 0, and strictly stable for Eq. (2) if
      and only if alpha < 3.
    * A run started exactly at p stays there."""
    a = np.array(_alpha_game(1.0)).reshape(3, 3)
    p = analytic.replicator_interior_equilibrium(a)
    assert p is not None
    assert np.allclose(p * 35, [15, 11, 9], atol=1e-12)
    assert np.allclose(a @ p * 35, [86, 86, 86], atol=1e-12)
    q = np.array([18, 17, 0]) / 35
    assert np.allclose(a @ q * 35, [53, 107, 86], atol=1e-12)
    # coefficients of e in F(p|p~) and F(q|p~), printed to two decimals
    assert round(float(p @ a @ q - p @ a @ p), 2) == -0.22
    assert round(float(q @ a @ q - q @ a @ p), 2) == -0.19

    # outside the open interval there is none (at the end points themselves one share is
    # exactly 0, which rounding can turn into a tiny positive number: not tested)
    for alpha in (-8.5, -8.001, 8.501, 9.0):
        assert analytic.replicator_interior_equilibrium(_alpha_game(alpha)) is None
    lo = analytic.replicator_interior_equilibrium(_alpha_game(-8.0 + 1e-9))
    hi = analytic.replicator_interior_equilibrium(_alpha_game(8.5 - 1e-9))
    assert lo is not None and hi is not None
    assert np.allclose(lo, [0.75, 0.25, 0.0], atol=1e-8) and np.allclose(hi, [0.0, 0.4, 0.6], atol=1e-8)
    # "these equilibrium points trace out a straight line"
    mid = analytic.replicator_interior_equilibrium(_alpha_game(2.0))
    assert mid is not None
    d1, d2 = mid - lo, hi - lo
    assert abs(d1[0] * d2[1] - d1[1] * d2[0]) < 1e-8 and abs(d1[0] * d2[2] - d1[2] * d2[0]) < 1e-8

    for alpha in (-7.9, -3.0, -0.01, 0.01, 1.0, 2.99, 3.01, 5.0, 8.4):
        game = _alpha_game(alpha)
        eq = analytic.replicator_interior_equilibrium(game)
        assert eq is not None
        assert analytic.replicator_is_regular_ess(game, eq) == (alpha < 0)
        assert bool(analytic.replicator_stability_eigenvalues(game, eq).real.max() < 0) == (alpha < 3)

    r = simulate("PM-053", payoff=_alpha_game(1.0), initial=p, max_time=50.0)
    assert np.max(np.abs(_shares(r, 3) - p)) < 1e-12
    assert r.scalars["final_mean_fitness"] == pytest.approx(86 / 35, abs=1e-12)


def test_replicator_stable_below_alpha_3_unstable_above() -> None:
    """Simulation against the paper's stability statement for the second example
    (p. 151): the interior equilibrium is strictly stable if and only if alpha < 3.

    * alpha = 1 (the paper's point 'dynamically stable, but not an ESS', Fig. 1)
      and alpha = 2: runs from eight random mixes all end at the equilibrium.
    * alpha = 4: a run started next to the equilibrium leaves it.  While the
      displacement is small it grows as exp(Re(lambda) t), lambda the eigenvalue
      of the linearisation (Sec. 4); measured over the stretch in which the
      distance is between 1e-5 and 1e-3, within 2 % (the fit covers few turns
      of the spiral, whose shape modulates the distance).
    * alpha = 4 at the end: the mix runs along the edges of the triangle, as in
      the last panel of Fig. 2, so one share is almost 0.

    Not asserted: the paper's statement that just above alpha = 3 there is a
    stable limit cycle around the equilibrium.  See docs/REGISTRY_ISSUES.md 9.x."""
    for alpha in (1.0, 2.0):
        game = _alpha_game(alpha)
        p = analytic.replicator_interior_equilibrium(game)
        assert p is not None
        for seed in range(8):
            r = simulate("PM-053", payoff=game, max_time=400.0, seed=seed)
            assert np.max(np.abs(_shares(r, 3)[-1] - p)) < 1e-9
            assert r.scalars["late_share_range"] < 1e-9

    game = _alpha_game(4.0)
    p = analytic.replicator_interior_equilibrium(game)
    assert p is not None
    rate = float(analytic.replicator_stability_eigenvalues(game, p).real.max())
    assert rate == pytest.approx(0.140625, abs=1e-12)
    r = simulate("PM-053", payoff=game, initial=p + np.array([1e-6, -1e-6, 0.0]), max_time=60.0)
    dist = np.linalg.norm(_shares(r, 3) - p, axis=1)
    small = (dist > 1e-5) & (dist < 1e-3)
    assert small.sum() > 50
    slope = float(np.polyfit(r.t[small], np.log(dist[small]), 1)[0])
    assert slope == pytest.approx(rate, rel=0.02)
    late = simulate("PM-053", payoff=game, initial=p + np.array([1e-6, -1e-6, 0.0]), max_time=400.0)
    assert late.scalars["smallest_final_share"] < 1e-6
    assert np.linalg.norm(_shares(late, 3)[-1] - p) > 0.3


def test_replicator_spiral_rate_of_cyclic_game() -> None:
    """The paper's first example (p. 150): for eps > 0 the centre (1/3, 1/3, 1/3)
    is a regular ESS and the linearised dynamic has eigenvalues
    -eps/3 +- i/sqrt(3) on sum(x) = 0.

    * The eigenvalues computed from the linearisation of Sec. 4 equal that formula.
    * Simulation, eps = 0.3, started 1e-4 from the centre: the distance to the
      centre decays at rate eps/3 (fit of the logarithm over the run, 0.5 %),
      and the displacement of one share changes sign every pi sqrt(3) time
      units (half a turn; mean spacing of the sign changes, 0.5 %, set by the
      201 output times).
    * 'A regular ESS is globally stable in a continuous linear game' (p. 150):
      runs from ten random mixes all end at the centre."""
    centre = np.full(3, 1 / 3)
    for eps in (0.05, 0.3, 1.0):
        game = _cyclic_game(eps)
        eq = analytic.replicator_interior_equilibrium(game)
        assert eq is not None and np.allclose(eq, centre, atol=1e-12)
        assert analytic.replicator_is_regular_ess(game, centre)
        ev = analytic.replicator_stability_eigenvalues(game, centre)
        assert np.allclose(sorted(ev, key=lambda z: z.imag),
                           [-eps / 3 - 1j / np.sqrt(3), -eps / 3 + 1j / np.sqrt(3)], atol=1e-12)
    # eps = 0: not a regular ESS (x A x = 0), eigenvalues purely imaginary
    assert not analytic.replicator_is_regular_ess(_cyclic_game(0.0), centre)

    eps = 0.3
    r = simulate("PM-053", payoff=_cyclic_game(eps), initial=centre + np.array([1e-4, -1e-4, 0.0]),
                 max_time=60.0)
    x = _shares(r, 3) - centre
    slope = float(np.polyfit(r.t, np.log(np.linalg.norm(x, axis=1)), 1)[0])
    assert slope == pytest.approx(-eps / 3, rel=5e-3)
    flips = np.flatnonzero(np.sign(x[:-1, 0]) != np.sign(x[1:, 0]))
    # locate each sign change by linear interpolation between output times
    when = r.t[flips] + (r.t[flips + 1] - r.t[flips]) * x[flips, 0] / (x[flips, 0] - x[flips + 1, 0])
    assert when.size >= 10
    assert float(np.diff(when).mean()) == pytest.approx(np.pi * np.sqrt(3), rel=5e-3)

    for seed in range(10):
        r = simulate("PM-053", payoff=_cyclic_game(0.5), max_time=250.0, seed=seed)
        assert np.max(np.abs(_shares(r, 3)[-1] - centre)) < 1e-9
