"""The mutualistic community (PM-201) against its source: Bastolla, Fortuna,
Pascual-Garcia, Ferrera, Luque, Bascompte, 'The architecture of mutualistic
networks minimizes competition and increases biodiversity', Nature 458,
1018-1020 (2009), Methods Eq. 7, and its Supplementary Information ('S' below).

The engine integrates Eq. 7.  It is compared with fixed points obtained
without integrating anything: a quadratic for one plant and one animal, the
linear systems of S Eqs. 2-5, the threshold of S Eqs. 9-10 for the fully
connected community, a root finder for a positive handling time, and the
equilibrium of pure competition found as a quadratic programme.  The source's
simulated example (S Fig. 1) is one draw of random numbers that are not
published; its outcome is compared in kind, over several draws.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.optimize import fsolve, nnls

from unde import analytic, simulate
from unde.models import get
from unde.substrates import StaticGraph, path, ring, star

#: no random spreads: every species of a group has the same parameters
PLAIN = {"growth_spread": 0.0, "competition_spread": 0.0, "mutualism_spread": 0.0}


def _two_sided(links: np.ndarray, weights: bool = False) -> StaticGraph:
    """Plants are nodes 0..P-1, animals the rest; ``links[i, k]`` joins plant i and animal k."""
    n_p, n_a = links.shape
    i, k = np.nonzero(links)
    return StaticGraph.from_edges(n_p + n_a, i, n_p + k, links[i, k].astype(float) if weights else None)


def _complete(n_p: int, n_a: int) -> StaticGraph:
    return _two_sided(np.ones((n_p, n_a)))


#: a perfectly nested network of 5 plants and 4 animals
NESTED = np.array([[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0]])


def test_one_plant_and_one_animal_reach_the_root_of_the_quadratic() -> None:
    """Equal parameters for both, so N_P = N_A = N with
    alpha - beta N + gamma N / (1 + h gamma N) = 0: a quadratic in N."""
    alpha, beta, gamma, h = 0.8, 1.3, 0.9, 0.25
    # -beta h gamma N^2 + (alpha h gamma - beta + gamma) N + alpha = 0
    roots = np.roots([-beta * h * gamma, alpha * h * gamma - beta + gamma, alpha])
    n_star = float(roots[roots > 0][0])
    run = simulate("PM-201", path(2), initial=[0.3, 0.05], max_time=300.0, **PLAIN,
                   growth_plants=alpha, growth_animals=alpha, competition_plants=beta,
                   competition_animals=beta, mutualism_plants=gamma, mutualism_animals=gamma,
                   handling_plants=h, handling_animals=h)
    assert run.node["abundance"] == pytest.approx([n_star, n_star], abs=1e-9)
    assert list(run.node["animal"]) == [0, 1]
    assert run.scalars["late_change"] < 1e-9 and run.scalars["species_present"] == 2
    # without the partner (no benefit): the logistic limit alpha / beta
    alone = simulate("PM-201", path(2), initial=[0.3, 0.05], max_time=300.0, **PLAIN, growth_plants=alpha,
                     growth_animals=alpha, competition_plants=beta, competition_animals=beta,
                     mutualism_plants=0.0, mutualism_animals=0.0)
    assert alone.node["abundance"] == pytest.approx([alpha / beta] * 2, abs=1e-9) and n_star > alpha / beta


def _matrices(links: np.ndarray, p: dict[str, float]) -> tuple[np.ndarray, ...]:
    n_p, n_a = links.shape
    beta_p = analytic.mean_field_competition(n_p, p["competition_plants"], p["rho_plants"])
    beta_a = analytic.mean_field_competition(n_a, p["competition_animals"], p["rho_animals"])
    return beta_p, beta_a, p["mutualism_plants"] * links, p["mutualism_animals"] * links.T


def test_weak_mutualism_fixed_point_on_a_nested_network() -> None:
    """S Eqs. 3-5 with a handling time of 0, for which they are exact: the
    plants end at the solution of C N = p with the effective competition
    C = beta_P - gamma_P beta_A^-1 gamma_A, different parameters for the two
    groups, on a nested network (the soft mean field of S Section 3.4)."""
    p = {"growth_plants": 1.0, "growth_animals": 0.6, "competition_plants": 1.2, "competition_animals": 0.9,
         "rho_plants": 0.15, "rho_animals": 0.3, "mutualism_plants": 0.12, "mutualism_animals": 0.2,
         "handling_plants": 0.0, "handling_animals": 0.0}
    beta_p, beta_a, gamma_p, gamma_a = _matrices(NESTED.astype(float), p)
    plants, animals = analytic.mutualism_weak_fixed_point(beta_p, beta_a, gamma_p, gamma_a,
                                                          np.full(5, 1.0), np.full(4, 0.6))
    effective, productivity = analytic.mutualism_effective_competition(
        beta_p, beta_a, gamma_p, gamma_a, np.full(5, 1.0), np.full(4, 0.6))
    assert effective @ plants == pytest.approx(productivity, abs=1e-12)  # S Eq. 3
    assert np.all(plants > 0) and np.all(animals > 0) and np.linalg.eigvalsh(effective).min() > 0
    # the point solves the two groups' equations jointly (Eq. 7 with h = 0, per individual)
    assert beta_p @ plants - gamma_p @ animals == pytest.approx(np.full(5, 1.0), abs=1e-12)
    assert beta_a @ animals - gamma_a @ plants == pytest.approx(np.full(4, 0.6), abs=1e-12)
    rng = np.random.default_rng(3)
    for _ in range(2):  # stable: reached from different starts
        run = simulate("PM-201", _two_sided(NESTED), initial=list(rng.uniform(0.05, 1.0, 9)),
                       max_time=400.0, n_plants=5, **PLAIN, **p)
        assert run.node["abundance"][:5] == pytest.approx(plants, abs=1e-8)
        assert run.node["abundance"][5:] == pytest.approx(animals, abs=1e-8)
    # generalist plants (more partners) end more abundant than specialists
    assert plants[0] > plants[1] > plants[2] > plants[4] and plants[2] == pytest.approx(plants[3])
    # the soft-mean-field form of the matrix, S Eq. 21, agrees with S Eq. 5 for equal groups
    q = {**p, "competition_animals": 1.2, "rho_animals": 0.15}
    bp, ba, gp, ga = _matrices(NESTED.astype(float), q)
    direct, _ = analytic.mutualism_effective_competition(bp, ba, gp, ga, np.zeros(5), np.zeros(4))
    ratio = analytic.mutualism_ratio(1.2, 1.2, 0.15, 0.15, 0.12, 0.2)
    s_bar = (1 - 0.15) / 0.15
    degree, shared = NESTED.sum(axis=1), NESTED @ NESTED.T
    eq21 = 1.2 * (1 - 0.15) * (np.eye(5) + 1 / s_bar + ratio * (np.outer(degree, degree) / (4 + s_bar) - shared))
    assert direct == pytest.approx(eq21, abs=1e-12)


def test_pure_competition_reaches_the_solution_of_eq_2() -> None:
    """Without mutualism each group is a competitive community.  When all
    growth rates allow it, the abundances solve beta N = alpha (S Eq. 2); when
    not, some species die out and the others solve it among themselves.  That
    equilibrium is the minimum of N.beta.N/2 - alpha.N over N >= 0, found here
    by non-negative least squares, without integrating."""
    g = _complete(12, 6)
    no_links = {"mutualism_plants": 0.0, "mutualism_animals": 0.0, "mutualism_spread": 0.0,
                "competition_spread": 0.0}
    even = simulate("PM-201", g, max_time=600.0, n_plants=12, seed=2, growth_spread=0.0, **no_links)
    assert even.node["abundance"][:12] == pytest.approx(0.975 / (1 + 0.23 * 11), abs=1e-9)
    assert even.node["abundance"][12:] == pytest.approx(0.975 / (1 + 0.23 * 5), abs=1e-9)
    for seed in (1, 2, 3):
        run = simulate("PM-201", g, max_time=60000.0, n_plants=12, seed=seed, growth_spread=0.4, **no_links)
        alpha = run.node["growth_rate"]
        assert alpha.min() >= 0.575 and alpha.max() <= 1.375 and np.ptp(alpha) > 0.4
        extinct = 0
        for group, size in ((slice(0, 12), 12), (slice(12, 18), 6)):
            beta = analytic.mean_field_competition(size, 1.0, 0.23)
            chol = np.linalg.cholesky(beta)  # beta = L L^T: the minimum of |L^T N - L^-1 alpha|^2
            expected, _ = nnls(chol.T, np.linalg.solve(chol, alpha[group]))
            assert run.node["abundance"][group] == pytest.approx(expected, abs=1e-7)
            extinct += int(np.count_nonzero(expected == 0))
            assert np.array_equal(run.node["present"][group], (expected > 0).astype(np.int8))
        assert extinct > 0  # a spread of growth rates this wide does not let all coexist
        assert run.scalars["species_present"] == 18 - extinct


def test_fully_connected_threshold_between_weak_and_strong_mutualism() -> None:
    """S Eqs. 9-10: in the fully connected community the weak-mutualism fixed
    point is stable while gamma_P gamma_A is below
    beta_P beta_A (rho_A + (1 - rho_A)/S_A)(rho_P + (1 - rho_P)/S_P); above it
    abundances are of the order of 1/h, and unbounded for h = 0."""
    n_p, n_a = 6, 4
    g = _complete(n_p, n_a)
    base = {"growth_plants": 1.0, "growth_animals": 1.0, "competition_plants": 1.0, "competition_animals": 1.5,
            "rho_plants": 0.2, "rho_animals": 0.4}
    limit = analytic.mutualism_weak_threshold(1.0, 1.5, 0.2, 0.4, n_p, n_a)
    assert limit == pytest.approx(1.5 * (0.4 + 0.6 / 4) * (0.2 + 0.8 / 6))
    start = list(np.random.default_rng(1).uniform(0.1, 0.5, n_p + n_a))
    for factor in (0.5, 0.9):  # below: the linear fixed point, every species alike within its group
        gamma = float(np.sqrt(factor * limit))
        p = {**base, "mutualism_plants": gamma, "mutualism_animals": gamma}
        run = simulate("PM-201", g, initial=start, max_time=3000.0, n_plants=n_p, **PLAIN, **p,
                       handling_plants=0.0, handling_animals=0.0)
        # two equations for the two common abundances
        m = np.array([[1.0 * (0.2 * n_p + 0.8), -gamma * n_a], [-gamma * n_p, 1.5 * (0.4 * n_a + 0.6)]])
        plant, animal = np.linalg.solve(m, [1.0, 1.0])
        assert run.node["abundance"][:n_p] == pytest.approx(plant, rel=1e-7)
        assert run.node["abundance"][n_p:] == pytest.approx(animal, rel=1e-7)
        # the effective interspecific competition of S Eq. 8 is below the direct one
        a = gamma * gamma * n_a / (1.0 * 1.5 * (n_a * 0.4 + 0.6))  # S Eq. 7
        effective, _ = analytic.mutualism_effective_competition(
            *_matrices(np.ones((n_p, n_a)), {**p}), np.ones(n_p), np.ones(n_a))
        rho_mut = effective[0, 1] / effective[0, 0]
        assert rho_mut == pytest.approx((0.2 - a) / (1 - a), rel=1e-12) and rho_mut < 0.2
        assert effective[0, 0] == pytest.approx(1.0 * (1 - a), rel=1e-12)  # S Eq. 6
    gamma = float(np.sqrt(1.1 * limit))
    p = {**base, "mutualism_plants": gamma, "mutualism_animals": gamma}
    burst = simulate("PM-201", g, initial=start, max_time=3000.0, n_plants=n_p, **PLAIN, **p,
                     handling_plants=0.0, handling_animals=0.0)
    assert burst.stop_reason == "size-limit" and burst.t[-1] < 3000.0  # unbounded in a finite time
    assert burst.node["abundance"].max() == pytest.approx(1e9, rel=1e-3)
    # strong mutualism with a handling time: 'equilibrium biomasses N of order 1/(h gamma)',
    # found by the source 'neglecting the terms h alpha'.  Without those terms the common
    # scaled abundances x = h N_P, y = h N_A solve two equations (S Eq. 11 for equal species):
    gamma = float(np.sqrt(4.0 * limit))
    p = {**base, "mutualism_plants": gamma, "mutualism_animals": gamma}
    own_p, own_a = 1.0 * (0.2 * n_p + 0.8), 1.5 * (0.4 * n_a + 0.6)

    def scaled(v: np.ndarray) -> list[float]:
        m_p, m_a = gamma * n_a * v[1], gamma * n_p * v[0]
        return [-own_p * v[0] + m_p / (1 + m_p), -own_a * v[1] + m_a / (1 + m_a)]

    x, y = fsolve(scaled, [1.0, 1.0], xtol=1e-14)
    assert x > 0.1 and y > 0.1
    gaps = []
    for h in (0.04, 0.02):
        run = simulate("PM-201", g, initial=start, max_time=300.0, n_plants=n_p, **PLAIN, **p,
                       handling_plants=h, handling_animals=h)
        assert run.scalars["late_change"] < 1e-7
        assert np.ptp(run.node["abundance"][:n_p]) < 1e-8  # equal species end equal
        gaps.append(h * run.node["abundance"][0] / x - 1.0)
        assert h * run.node["abundance"][-1] / y - 1.0 == pytest.approx(gaps[-1], rel=0.3)
    # the neglected terms are of order h alpha: the gap is small and halves with h
    assert 0 < gaps[1] < 0.1 and gaps[1] / gaps[0] == pytest.approx(0.5, abs=0.05)


def _residual(n: np.ndarray, links: np.ndarray, p: dict[str, float], alpha_p: np.ndarray,
              alpha_a: np.ndarray) -> np.ndarray:
    """The brackets of Eq. 7 for plants and animals, written with dense matrices."""
    n_p = links.shape[0]
    beta_p, beta_a, gamma_p, gamma_a = _matrices(links, p)
    plants, animals = n[:n_p], n[n_p:]
    m_p, m_a = gamma_p @ animals, gamma_a @ plants
    return np.concatenate([alpha_p - beta_p @ plants + m_p / (1 + p["handling_plants"] * m_p),
                           alpha_a - beta_a @ animals + m_a / (1 + p["handling_animals"] * m_a)])


def test_fixed_point_with_handling_time_agrees_with_a_root_finder() -> None:
    """A positive handling time, different for the two groups, and the model's
    default values: the state the run ends in makes the bracket of Eq. 7 vanish
    for every species, and equals the root found by a solver started from the
    h = 0 solution."""
    defaults = {q.name: float(q.default) for q in get("PM-201").params}  # type: ignore[arg-type]
    for p in (defaults, {**defaults, "handling_plants": 0.6, "handling_animals": 0.05, "mutualism_plants": 0.3,
                         "growth_animals": 0.4, "rho_animals": 0.1}):
        links = NESTED.astype(float)
        alpha_p, alpha_a = np.full(5, p["growth_plants"]), np.full(4, p["growth_animals"])
        guess = np.concatenate(analytic.mutualism_weak_fixed_point(*_matrices(links, p), alpha_p, alpha_a))
        root = fsolve(_residual, guess, args=(links, p, alpha_p, alpha_a), xtol=1e-13)
        assert np.all(root > 0) and np.max(np.abs(_residual(root, links, p, alpha_p, alpha_a))) < 1e-11
        named = {k: v for k, v in p.items() if not k.endswith("_spread") and k != "n_plants"}
        run = simulate("PM-201", _two_sided(NESTED), initial=[0.2] * 9, max_time=500.0, n_plants=5,
                       **PLAIN, **named)
        assert run.node["abundance"] == pytest.approx(root, abs=1e-8)
        # the handling time matters: the h = 0 solution is not a root
        assert np.max(np.abs(root - guess)) > 1e-3


def test_link_weights_and_drawn_coefficients_enter_as_in_eq_7() -> None:
    """Weights multiply the strength of a link, and the drawn growth rates lie
    in the stated interval and enter the fixed point as alpha_i."""
    weights = NESTED * np.array([[1.0, 0.5, 2.0, 1.5]])
    p = {"growth_plants": 1.0, "growth_animals": 0.8, "competition_plants": 1.0, "competition_animals": 1.0,
         "rho_plants": 0.2, "rho_animals": 0.2, "mutualism_plants": 0.1, "mutualism_animals": 0.15,
         "handling_plants": 0.0, "handling_animals": 0.0}
    run = simulate("PM-201", _two_sided(weights, weights=True), max_time=600.0, n_plants=5, seed=11,
                   growth_spread=0.1, competition_spread=0.0, mutualism_spread=0.0, **p)
    alpha = run.node["growth_rate"]
    assert np.all(np.abs(alpha[:5] - 1.0) <= 0.1) and np.all(np.abs(alpha[5:] - 0.8) <= 0.1)
    assert np.unique(alpha).size == 9
    plants, animals = analytic.mutualism_weak_fixed_point(*_matrices(weights, p), alpha[:5], alpha[5:])
    assert run.node["abundance"] == pytest.approx(np.concatenate([plants, animals]), abs=1e-8)
    assert list(run.node["partners"]) == [4, 3, 2, 2, 1, 5, 4, 2, 1]
    # the groups found from the links (n_plants = 0) are the same as the ones given
    found = simulate("PM-201", _two_sided(weights, weights=True), max_time=600.0, seed=11,
                     growth_spread=0.1, competition_spread=0.0, mutualism_spread=0.0, **p)
    assert np.array_equal(found.node["animal"], run.node["animal"])
    assert np.array_equal(found.node["abundance"], run.node["abundance"])
    # a star: the hub is the only plant; an odd ring is not two-sided
    hub = simulate("PM-201", star(6), max_time=5.0)
    assert hub.scalars["n_plants"] == 1 and hub.scalars["n_animals"] == 5
    with pytest.raises(ValueError, match="two-sided"):
        simulate("PM-201", ring(5), max_time=5.0)
    with pytest.raises(ValueError, match="two-sided"):
        simulate("PM-201", path(4), max_time=5.0, n_plants=2)
    # drawn competition coefficients and strengths: the run still ends where Eq. 7 vanishes
    noisy = simulate("PM-201", _complete(5, 4), max_time=3000.0, n_plants=5, seed=4)
    assert noisy.scalars["late_change"] < 1e-9
    again = simulate("PM-201", _complete(5, 4), max_time=3000.0, n_plants=5, seed=4)
    other = simulate("PM-201", _complete(5, 4), max_time=3000.0, n_plants=5, seed=5)
    assert np.array_equal(noisy.node["abundance"], again.node["abundance"])
    assert not np.allclose(noisy.node["abundance"], other.node["abundance"])


def _counts(run: Any) -> tuple[int, int]:
    return int(run.scalars["final_plants_present"]), int(run.scalars["final_animals_present"])


def test_mutualism_lets_more_species_persist_as_in_supplementary_fig_1() -> None:
    """S Fig. 1: a fully connected community of 50 plant and 25 animal species
    with the caption's parameter intervals (the model's defaults).  'The same
    system without mutualism leads to the extinction of one animal and 17
    plant species.'  The source's draw is not published, so the exact counts
    cannot be compared.  In 300 draws of the parameters the equilibrium of
    pure competition (found exactly, as in the test above) loses 14.8 +- 2.4
    plant species (6 to 22) and 1.0 +- 1.1 animal species (0 to 5), so the
    source's 17 and 1 are an ordinary draw (REGISTRY_ISSUES 19.D.1).  Checked
    here on three draws: every species persists with mutualism, plants die out
    without it, and the abundances are more than twice as high with it."""
    g = _complete(50, 25)
    off = {"mutualism_plants": 0.0, "mutualism_animals": 0.0, "mutualism_spread": 0.0}
    lost_plants = []
    for seed in (0, 1, 2):
        with_links = simulate("PM-201", g, max_time=200.0, n_plants=50, seed=seed)  # the figure's span
        assert _counts(with_links) == (50, 25)
        assert with_links.scalars["late_change"] < 1e-3  # 'attained a fixed point after a short transient'
        assert with_links.node["abundance"].max() < 1.0  # the figure's axes end at 0.6 and 1
        long_with = simulate("PM-201", g, max_time=20000.0, n_plants=50, seed=seed)
        assert _counts(long_with) == (50, 25)
        assert long_with.node["abundance"] == pytest.approx(with_links.node["abundance"], abs=1e-3)
        without = simulate("PM-201", g, max_time=20000.0, n_plants=50, seed=seed, **off)
        plants, animals = _counts(without)
        lost_plants.append(50 - plants)
        assert 50 - plants >= 8 and 25 - animals <= 5
        assert long_with.scalars["final_plant_abundance"] > 2 * without.scalars["final_plant_abundance"]
        assert long_with.scalars["final_animal_abundance"] > 2 * without.scalars["final_animal_abundance"]
    assert 10 <= np.mean(lost_plants) <= 20
    # the caption: 'This parameter combination corresponds to the weak mutualism regime'
    assert 0.2 * 0.2 < analytic.mutualism_weak_threshold(1.0, 1.0, 0.23, 0.23, 50, 25)


def test_nestedness_of_the_methods() -> None:
    """eta = sum_{i<j} n_ij / sum_{i<j} min(n_i, n_j): 1 for a nested matrix,
    0 when no two rows share a partner, and a hand-counted case."""
    assert analytic.nestedness(NESTED) == 1.0 and analytic.nestedness(NESTED.T) == 1.0
    assert analytic.nestedness(np.eye(4)) == 0.0
    assert analytic.nestedness(np.ones((3, 5))) == 1.0
    # rows {0,1}, {1,2}, {2}: shared 1 + 0 + 1 = 2; smaller degrees 2 + 1 + 1 = 4
    assert analytic.nestedness([[1, 1, 0], [0, 1, 1], [0, 0, 1]]) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="not defined"):
        analytic.nestedness([[1, 0], [0, 0]])
