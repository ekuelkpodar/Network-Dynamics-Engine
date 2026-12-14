"""Verification of the self-organizing hierarchy (PM-237) against Bonabeau,
Theraulaz, Deneubourg, 'Phase diagram of a model of self-organizing
hierarchies', Physica A 217, 373-392 (1995).  Section, equation and figure
numbers are that paper's."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.special import expit

from unde import analytic, simulate
from unde.engines.e12_insects import hierarchy_steps
from unde.engines.rng import seed_state

Arr = NDArray[np.float64]


def _pair_on_one_site(eta: float, mu: float, steps: int, seed: int) -> tuple[Arr, NDArray[np.int64]]:
    """The engine's kernel for two individuals on a lattice of one site: they
    cannot move and fight in every time step."""
    force = np.zeros(2)
    wins, losses = np.zeros(2, np.int64), np.zeros(2, np.int64)
    fights = hierarchy_steps(1, np.zeros(2, np.int64), np.array([0], np.int32), np.array([1], np.int32),
                             force, wins, losses, eta, mu, False, steps, seed_state(np.uint64(seed)))
    assert fights == steps and wins.sum() == steps and np.array_equal(wins, losses[::-1])
    return force, wins


def test_two_individuals_on_one_site_follow_the_exact_chain() -> None:
    """Sec. 1 and 2, by exact enumeration: two individuals that fight in every
    step.  The eight sequences of three outcomes are followed with the rule
    written out here (win with probability 1 / (1 + exp(-eta (F_i - F_j))),
    forces +1 and -1, then F -> F - mu tanh F); the number of wins of the first
    individual in 40 000 runs of the kernel is compared with the result."""
    eta, mu, steps, runs = 0.7, 0.3, 3, 40_000
    exact = np.zeros(steps + 1)
    final: dict[tuple[int, ...], tuple[float, float]] = {}
    for outcome in itertools.product((1, 0), repeat=steps):
        f0 = f1 = 0.0
        prob = 1.0
        for first_wins in outcome:
            q = 1.0 / (1.0 + math.exp(-eta * (f0 - f1)))
            prob *= q if first_wins else 1.0 - q
            f0, f1 = (f0 + 1.0, f1 - 1.0) if first_wins else (f0 - 1.0, f1 + 1.0)
            f0, f1 = f0 - mu * math.tanh(f0), f1 - mu * math.tanh(f1)
        exact[sum(outcome)] += prob
        final[outcome] = (f0, f1)
    assert exact.sum() == pytest.approx(1.0)
    # winning makes winning likelier: three wins in a row are likelier than 1/8
    assert exact[3] > 0.2 and exact[3] == pytest.approx(exact[0])
    counts = np.zeros(steps + 1)
    for seed in range(runs):
        force, wins = _pair_on_one_site(eta, mu, steps, seed)
        counts[wins[0]] += 1
        if wins[0] in (0, steps):  # the forces of the two one-sided sequences, exactly
            want = final[(1,) * steps if wins[0] == steps else (0,) * steps]
            assert force[0] == pytest.approx(want[0], abs=1e-12)
            assert force[1] == pytest.approx(want[1], abs=1e-12)
    chi2 = float(((counts - runs * exact) ** 2 / (runs * exact)).sum())
    assert chi2 < 21.1  # 3 degrees of freedom, p = 1e-4


def test_forces_after_one_fight_are_exact() -> None:
    """One time step through the public interface: the winner's force is
    1 - mu tanh(1), the loser's the negative (Sec. 2); with the linear rule
    1 - mu."""
    for relaxation, size in (("tanh", 1.0 - 0.25 * math.tanh(1.0)), ("linear", 0.75)):
        r = simulate("PM-237", individuals=2, density=2.0, mu=0.25, relaxation=relaxation,
                     steps_per_record=1, max_steps=1, seed=3)
        assert r.scalars["lattice_side"] == 1 and r.scalars["fights"] == 1
        assert sorted(r.node["force"]) == pytest.approx([-size, size], abs=1e-14)
        assert sorted(r.node["dominance_index"]) == [0.0, 1.0]
        assert r.scalars["hierarchy_variance"] == pytest.approx(0.5)


def test_bookkeeping_and_site_limit() -> None:
    """Every fight has one winner and one loser, no site ever holds more than
    two individuals (Sec. 2), and without forgetting the force is wins minus
    losses (Sec. 1)."""
    r = simulate("PM-237", individuals=300, density=1.2, mu=0.0, steps_per_record=7, max_steps=30,
                 seed=5)
    side = r.scalars["lattice_side"]
    assert r.scalars["density"] == pytest.approx(300 / side ** 2)
    assert r.node["wins"].sum() == r.node["losses"].sum() == r.scalars["fights"] > 0
    assert r.scalars["time_steps"] == 210
    assert np.array_equal(r.node["force"], r.node["wins"] - r.node["losses"])
    occupancy = np.bincount(r.node["row"] * side + r.node["column"], minlength=side * side)
    assert occupancy.max() == 2 and occupancy.sum() == 300
    fought = r.node["wins"] + r.node["losses"]
    index = r.node["dominance_index"]
    assert np.all(index[fought == 0] == 0.5)
    assert index[fought > 0] == pytest.approx(r.node["wins"][fought > 0] / fought[fought > 0])
    assert r.scalars["hierarchy_variance"] == pytest.approx(((index - 0.5) ** 2).sum())
    assert r.series["hierarchy variance per individual"][-1] == pytest.approx(
        r.scalars["hierarchy_variance"] / 300)
    # the recorded share of individuals fighting per step adds up to the fights
    assert r.series["fights per individual per step"][1:].sum() * 300 * 7 / 2 == pytest.approx(
        r.scalars["fights"])
    same = simulate("PM-237", individuals=300, density=1.2, mu=0.0, steps_per_record=7, max_steps=30,
                    seed=5)
    other = simulate("PM-237", individuals=300, density=1.2, mu=0.0, steps_per_record=7, max_steps=30,
                     seed=6)
    assert np.array_equal(same.node["force"], r.node["force"])
    assert not np.array_equal(other.node["force"], r.node["force"])


@pytest.mark.parametrize("density", [0.1, 0.5, 1.5])
def test_meeting_rate_of_the_walk(density: float) -> None:
    """The walk with at most two per site leaves every arrangement equally
    likely, so the share of individuals that share a site, and fight, per step
    is 2 p_2 / rho with site occupancies distributed as z^k / k! (own
    calculation, unde.analytic.hierarchy_meeting_rate).  The fights of 500
    individuals over 20 000 steps are compared with it.  Tolerance 2%: five
    such runs lay within 0.9% of it at density 0.1 and within 0.2% at the
    higher densities."""
    r = simulate("PM-237", individuals=500, density=density, steps_per_record=100, max_steps=200,
                 seed=11)
    want = analytic.hierarchy_meeting_rate(r.scalars["density"])
    assert r.scalars["fights_per_individual_per_step"] == pytest.approx(want, rel=0.02)
    # at low density it is close to the density itself
    assert analytic.hierarchy_meeting_rate(0.01) == pytest.approx(0.01, rel=0.03)


def _order(seed: int, **params: float) -> float:
    """sigma^2 / N after 100 000 time steps with 500 individuals."""
    r = simulate("PM-237", seed=seed, **params)
    assert r.scalars["time_steps"] == 100_000 and r.scalars["n_individuals"] == 500
    return float(r.scalars["hierarchy_variance_per_individual"])


def test_no_hierarchy_below_the_critical_density_of_fig_6() -> None:
    """Fig. 6 (N = 500, eta = 5, mu = 0.1): the plotted order parameter is zero
    on the scale of the figure (which runs to 0.1) for densities below about
    0.1.  The source's figure is after 10^6 steps; here after 10^5."""
    for density in (0.05, 0.08):
        assert _order(1, density=density) < 0.005


def test_hierarchy_above_the_critical_density_of_fig_6() -> None:
    """Fig. 6: about 0.07 at density 0.2 and about 0.08 at 0.5, read from the
    figure to about 0.005.  (The quantity is sigma^2 / N; the figure's label
    sigma / N cannot be meant, since sigma / N is at most 1 / (2 sqrt(N)).)"""
    assert _order(1, density=0.2) == pytest.approx(0.07, abs=0.008)
    assert _order(1, density=0.5) == pytest.approx(0.08, abs=0.008)
    # the plateau is the evenly spread ranking, 1/12
    assert _order(2, density=0.5) == pytest.approx(1.0 / 12.0, abs=0.004)


def test_small_eta_needs_a_higher_density_as_in_fig_5() -> None:
    """Fig. 5: for eta = 0.05 the order parameter is still zero at densities
    where it is well developed for eta = 5, and it is developed at density
    0.3.  (The values plotted near the rise are not asserted: after 10^5
    steps the run at density 0.3 has reached about 0.044, after 10^6 steps
    0.069, where the figure shows about 0.08.)"""
    assert _order(1, density=0.15, eta=0.05) < 0.002
    assert _order(1, density=0.15) > 0.03
    assert _order(1, density=0.3, eta=0.05) > 0.03


def test_linear_profile_without_forgetting() -> None:
    """Sec. 3 (Eqs. 4-5 and the text before them): without forgetting the
    dominance index is linear in the rank, as in the Monte Carlo simulations
    the source cites.  The sorted indices of 500 individuals are compared with
    the straight line from 0 to 1, and the order parameter with its value for
    that line."""
    r = simulate("PM-237", density=0.5, mu=0.0, seed=4)
    index = np.sort(r.node["dominance_index"])
    line = np.arange(500) / 499.0
    assert np.abs(index - line).max() < 0.03
    want = analytic.hierarchy_linear_profile_variance(500)
    assert want == pytest.approx(((line - 0.5) ** 2).sum())
    assert r.scalars["hierarchy_variance"] == pytest.approx(want, rel=0.02)


def _mean_field_rates(force: Arr, rho: float, eta: float, mu: float) -> tuple[Arr, Arr]:
    """Eq. 2 written out: (dD/dt, dS/dt) for N + 1 individuals."""
    n = force.size - 1
    win = expit(eta * (force[:, None] - force[None, :]))
    np.fill_diagonal(win, 0.0)
    lose = win.T  # the probability to lose against j is j's probability to win
    return rho / n * win.sum(axis=1), rho / n * lose.sum(axis=1)


def _force_rate(force: Arr, rho: float, eta: float, mu: float) -> Arr:
    won, lost = _mean_field_rates(force, rho, eta, mu)
    return np.asarray(won - lost - mu * np.tanh(force), np.float64)


@pytest.mark.parametrize("individuals", [2, 11])
def test_mean_field_threshold_is_where_the_flat_state_loses_stability(individuals: int) -> None:
    """Secs. 3, 4 and 5.1: the flat state F = 0 of Eq. 2 is stable below
    rho = 2 mu / [eta (1 + 1/N)] and unstable above.  The Jacobian of Eq. 2 at
    F = 0 is taken numerically here and its largest eigenvalue changes sign at
    the value of unde.analytic."""
    eta, mu = 1.3, 0.1
    critical = analytic.hierarchy_mean_field_critical_density(mu, eta, individuals)
    if individuals == 2:
        assert critical == pytest.approx(mu / eta)  # Sec. 4
    assert analytic.hierarchy_tricritical_eta(2) == 1.0  # Sec. 4

    def largest(rho: float) -> float:
        h = 1e-6
        jac = np.empty((individuals, individuals))
        for j in range(individuals):
            up, down = np.zeros(individuals), np.zeros(individuals)
            up[j], down[j] = h, -h
            jac[:, j] = (_force_rate(up, rho, eta, mu) - _force_rate(down, rho, eta, mu)) / (2 * h)
        return float(np.linalg.eigvals(jac).real.max())

    assert largest(0.98 * critical) < 0.0 < largest(1.02 * critical)
    assert largest(critical) == pytest.approx(0.0, abs=1e-8)


def test_mean_field_profile_of_eq_17() -> None:
    """Eq. 17 and Fig. 12 (N = 10, mu = 0.1, the tricritical eta).  Eq. 2 is
    integrated here (Euler, from D = S = 1 as in the source, with small random
    forces to leave the flat state).

    The source derives Eq. 17 with the relation F_i / (rho t) = 2 X_i - 1,
    which holds for X = D / (D + S) only without forgetting.  What Eq. 17
    describes is therefore the index 1/2 + F_i / (2 rho t): i/N shifted by
    mu / (2 rho) towards 1/2, and flat in the middle.  That is confirmed.
    The index counted from wins and losses is i/N itself where the ranking
    is strict (shown for rho = 1), not Eq. 17."""
    individuals, mu = 11, 0.1
    eta = analytic.hierarchy_tricritical_eta(individuals)
    assert eta == pytest.approx(2.0 / 1.1)
    dt, steps = 0.05, 100_000
    for rho in (1.0, 0.25):
        rng = np.random.default_rng(2)
        force = 0.01 * rng.standard_normal(individuals)
        won, lost = np.ones(individuals), np.ones(individuals)
        for _ in range(steps):
            d_won, d_lost = _mean_field_rates(force, rho, eta, mu)
            won += dt * d_won
            lost += dt * d_lost
            force += dt * (d_won - d_lost - mu * np.tanh(force))
        from_force = np.sort(0.5 + force / (2 * rho * dt * steps))
        want = analytic.hierarchy_mean_field_profile(individuals, rho, mu)
        assert from_force == pytest.approx(want, abs=0.01)
        # the ends: 0 + mu / (2 rho) and 1 - mu / (2 rho)
        assert want[0] == pytest.approx(mu / (2 * rho)) and want[-1] == pytest.approx(1 - mu / (2 * rho))
        if rho == 1.0:
            counted = np.sort(won / (won + lost))
            assert counted == pytest.approx(np.arange(individuals) / 10.0, abs=0.002)
            assert abs(counted[0] - want[0]) > 0.04  # not Eq. 17
    # at rho = 0.25 the middle ranks are flat (|i/N - 1/2| <= mu / (2 rho) = 0.2)
    assert want[3:8] == pytest.approx(0.5) and want[2] == pytest.approx(0.4)
    # below rho = mu the profile is flat (Eq. 18)
    assert np.all(analytic.hierarchy_mean_field_profile(individuals, 0.05, mu) == 0.5)
