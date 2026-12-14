"""Verification of the Ant System (PM-066) against Dorigo, Maniezzo, Colorni,
'Ant System: optimization by a colony of cooperating agents', IEEE Trans.
Systems, Man, and Cybernetics - Part B 26(1), 29-41 (1996).  Formula, section,
figure and table numbers are that paper's."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from numpy.typing import NDArray

from unde import analytic, simulate
from unde.engines.e12_insects import (
    build_tours,
    distances,
    grid_towns,
    lay_trail,
    log_weights,
    same_tour,
    tour_length,
)
from unde.engines.rng import seed_state

Arr = NDArray[np.float64]
Ints = NDArray[np.int64]

#: the best parameter set the source found for ant-cycle (Table I): alpha, beta, rho (Q = 100)
BEST = {"alpha": 1.0, "beta": 5.0, "rho": 0.5}


def _tours(tau: Arr, eta: Arr, alpha: float, beta: float, ants: int, start: int, seed: int) -> Ints:
    """Tours of the engine's kernel for a given trail and visibility."""
    n = tau.shape[0]
    tours = np.zeros((ants, n), np.int64)
    with np.errstate(divide="ignore"):
        attract_log = beta * np.log(eta)
    build_tours(log_weights(tau, attract_log, alpha), eta ** beta, np.full(ants, start, np.int64), tours, np.zeros(n, np.bool_),
                seed_state(np.uint64(seed)))
    return tours


def test_tours_follow_formula_4() -> None:
    """Formula 4 by exact enumeration: five towns at uneven places and an
    uneven trail.  The probability of each of the 24 tours from town 0 is the
    product of its four choices, each tau^alpha eta^beta over the sum over the
    towns not yet visited (written out here); 100 000 ants of the kernel are
    compared with it."""
    rng = np.random.default_rng(7)
    towns = rng.random((5, 2)) * 10
    dist = distances(towns)
    trail = rng.random((5, 5)) + 0.2
    trail = (trail + trail.T) / 2
    alpha, beta = 1.5, 2.0
    eta = np.zeros((5, 5))
    eta[dist > 0] = 1.0 / dist[dist > 0]
    exact: dict[tuple[int, ...], float] = {}
    for rest in itertools.permutations(range(1, 5)):
        prob, here, left = 1.0, 0, [1, 2, 3, 4]
        for town in rest:
            weights = {j: trail[here, j] ** alpha * eta[here, j] ** beta for j in left}
            prob *= weights[town] / sum(weights.values())
            # the same number from the closed form of unde.analytic
            allowed = np.isin(np.arange(5), left)
            assert analytic.ant_transition_probabilities(trail[here], eta[here], alpha, beta,
                                                         allowed)[town] == pytest.approx(
                weights[town] / sum(weights.values()))
            left.remove(town)
            here = town
        exact[(0, *rest)] = prob
    assert sum(exact.values()) == pytest.approx(1.0)
    ants = 100_000
    tours = _tours(trail, eta, alpha, beta, ants, 0, 3)
    assert np.all(np.sort(tours, axis=1) == np.arange(5))  # every town once: the tabu list
    counts = {key: 0 for key in exact}
    for row in tours:
        counts[tuple(int(v) for v in row)] += 1
    chi2 = sum((counts[key] - ants * p) ** 2 / (ants * p) for key, p in exact.items())
    assert min(ants * p for p in exact.values()) > 20
    assert chi2 < 58.6  # 23 degrees of freedom, p = 1e-4


def test_trail_update_is_formulas_1_to_3() -> None:
    """tau(t + n) = rho tau(t) + sum_k Delta tau^k, with Delta tau^k = Q / L_k
    on the edges of ant k's tour and 0 elsewhere, written out edge by edge."""
    rng = np.random.default_rng(1)
    n, ants, rho, q = 7, 9, 0.6, 50.0
    dist = distances(rng.random((n, 2)))
    tours = np.array([rng.permutation(n) for _ in range(ants)], np.int64)
    lengths = np.array([tour_length(dist, t) for t in tours])
    for k in range(ants):  # the length, the slow way
        assert lengths[k] == pytest.approx(sum(dist[tours[k, s], tours[k, (s + 1) % n]] for s in range(n)))
    tau0 = rng.random((n, n))
    tau0 = (tau0 + tau0.T) / 2
    tau = tau0.copy()
    lay_trail(tau, tours, lengths, rho, q, tours[0], lengths[0], 0.0)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            laid = 0.0
            for k in range(ants):
                edges = {frozenset((int(tours[k, s]), int(tours[k, (s + 1) % n]))) for s in range(n)}
                if frozenset((i, j)) in edges:
                    laid += q / lengths[k]
            assert tau[i, j] == pytest.approx(rho * tau0[i, j] + laid, abs=1e-12)
    assert np.array_equal(tau, tau.T)


def test_trail_budget_is_exact() -> None:
    """A whole cycle through the public interface: every ant lays Q / L_k on
    each of the n edges of its tour, so the trail summed over all edges after
    one cycle is rho c (number of edges) + Q n sum_k 1 / L_k (formulas 1-3).
    The sum over ants is bounded with the lengths the run reports."""
    r = simulate("PM-066", grid_side=3, c=0.3, rho=0.7, Q=20.0, max_steps=1, seed=2)
    n, ants = 9, 9
    assert r.scalars["n_towns"] == n and r.scalars["n_ants"] == ants and r.scalars["cycles"] == 1
    assert r.events["edge_trail"].size == n * (n - 1) // 2
    total = float(r.events["edge_trail"].sum())
    laid = total - 0.7 * 0.3 * n * (n - 1) / 2
    shortest, mean = r.scalars["last_cycle_shortest"], r.scalars["last_cycle_mean"]
    # sum_k 1/L_k lies between m / (longest) and m / (shortest), and is at least m / mean
    assert 20.0 * n * ants / mean - 1e-9 <= laid <= 20.0 * n * ants / shortest + 1e-9
    # an edge no ant used has rho c; no edge has less
    assert r.scalars["smallest_trail"] == pytest.approx(0.7 * 0.3)
    assert r.events["edge_trail"].min() == pytest.approx(0.7 * 0.3)


def test_three_towns_exact() -> None:
    """With three towns every tour is the same triangle, so after one cycle
    every edge has rho c + m Q / L exactly (formula 1), and the run ends at
    once because all ants made the same tour (Sec. III, stagnation)."""
    towns = [0.0, 3.0, 0.0, 0.0, 0.0, 4.0]  # x of the three towns, then y: a 3-4-5 triangle
    r = simulate("PM-066", initial=towns, c=0.4, rho=0.5, Q=100.0, seed=1)
    assert r.stop_reason == "absorbed" and r.scalars["cycles"] == 1 and r.scalars["stagnated"] == 1
    assert r.scalars["best_tour_length"] == pytest.approx(12.0)
    want = 0.5 * 0.4 + 3 * 100.0 / 12.0
    assert r.events["edge_trail"] == pytest.approx([want] * 3, abs=1e-12)
    assert want == pytest.approx(analytic.ant_repeated_tour_trail(0.4, 0.5, 100.0, 3, 12.0, 1))
    # the closed form over more cycles, against the recursion of formula 1
    tau = 0.4
    for _ in range(25):
        tau = 0.5 * tau + 3 * 100.0 / 12.0
    assert analytic.ant_repeated_tour_trail(0.4, 0.5, 100.0, 3, 12.0, 25) == pytest.approx(tau)
    assert tau == pytest.approx(3 * 100.0 / (12.0 * 0.5), rel=1e-6)


def test_vanished_trails_fall_back_on_visibility() -> None:
    """Formula 4 is 0/0 when every trail an ant could follow is exactly zero;
    the engine then chooses by visibility alone (formula 4 for equal trails).
    Checked with a weight matrix of zeros against the exact first-move
    probabilities."""
    towns = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [4.0, 0.0]])
    dist = distances(towns)
    eta = np.zeros((4, 4))
    eta[dist > 0] = 1.0 / dist[dist > 0]
    ants = 40_000
    tours = _tours(np.zeros((4, 4)), eta, 1.0, 2.0, ants, 0, 5)
    want = eta[0] ** 2 / (eta[0] ** 2).sum()
    got = np.bincount(tours[:, 1], minlength=4) / ants
    assert got[0] == 0.0
    for j in (1, 2, 3):
        sd = math.sqrt(want[j] * (1 - want[j]) / ants)
        assert abs(got[j] - want[j]) < 4.5 * sd


def test_shortest_tour_of_the_three_by_three_grid_by_enumeration() -> None:
    """The nine towns of a 3 x 3 grid: the shortest of all 8!/2 tours, found
    by enumeration here, is (9 - 1 + sqrt 2) x edge, and the ants find it in
    every one of ten runs."""
    dist = distances(grid_towns(3, 10.0))
    best = min(tour_length(dist, np.array((0, *rest), np.int64))
               for rest in itertools.permutations(range(1, 9)) if rest[0] < rest[-1])
    assert best == pytest.approx(80.0 + 10.0 * math.sqrt(2.0))
    assert analytic.ant_grid_shortest_tour(3) == pytest.approx(best)
    for seed in range(10):
        r = simulate("PM-066", grid_side=3, max_steps=200, seed=seed, **BEST)
        assert r.scalars["best_tour_length"] == pytest.approx(best)
        # the tour the run returns has that length and visits every town once
        order = np.argsort(r.node["place_in_best_tour"])
        assert sorted(order) == list(range(9))
        assert tour_length(dist, order.astype(np.int64)) == pytest.approx(best)
        assert np.array_equal(r.node["next_in_best_tour"][order], np.roll(order, -1))


@pytest.mark.parametrize(("side", "limit"), [(4, 100), (5, 200), (6, 600)], ids=["4", "5", "6"])
def test_grid_optima_of_table_2(side: int, limit: int) -> None:
    """Table II: on the T x T grids with edge 10 'the algorithm always found
    the optimal solution', 160, 254.1 and 360 for T = 4, 5, 6.  Ten runs each
    with the source's best parameter set (the table does not say which set
    was used, so its numbers of cycles, 5.6, 13.6 and 60, are not asserted;
    measured here with beta = 5: about 3, 6 and 27, and with beta = 2: about
    8, 15 and 78)."""
    table = {4: 160.0, 5: 254.1, 6: 360.0}[side]
    best = analytic.ant_grid_shortest_tour(side, 10.0)
    assert best == pytest.approx(table, abs=0.05)
    # no tour can be shorter: every town has two edges of length at least 10
    assert best >= side * side * 10.0
    for seed in range(10):
        r = simulate("PM-066", grid_side=side, max_steps=limit, seed=seed, **BEST)
        assert r.scalars["best_tour_length"] == pytest.approx(best, abs=1e-9)
        assert r.series["best tour length"][-1] == pytest.approx(best, abs=1e-9)
        # the best so far never gets worse
        assert np.all(np.diff(r.series["best tour length"][1:]) <= 1e-12)


def test_communication_helps_as_in_fig_12() -> None:
    """Sec. V-A and Fig. 12 (the 4 x 4 grid): ants that use the trail
    (alpha = 1) find the optimum in fewer cycles than ants that ignore it
    (alpha = 0).  Thirty runs each; measured means about 3 and 10 cycles, the
    second with a standard error of about 1.7, so a factor of 0.6 between them
    is more than five standard errors from equality."""
    def cycles(alpha: float) -> float:
        found = []
        for seed in range(30):
            r = simulate("PM-066", alpha=alpha, beta=5.0, max_steps=300, seed=seed)
            assert r.scalars["best_tour_length"] == pytest.approx(160.0)
            found.append(r.scalars["best_found_in_cycle"])
        return float(np.mean(found))

    assert cycles(1.0) < 0.6 * cycles(0.0)


def test_stagnation_ends_the_run() -> None:
    """Secs. III and IV (Fig. 8): 'For high values of alpha the algorithm
    enters the stagnation behavior very quickly without finding very good
    solutions.'  With alpha = 5 on the 5 x 5 grid, 8 of 10 runs measured here
    end within 20 cycles because all ants make the same tour, and none of the
    ten finds the optimum (the other two settle on a few tours that differ by
    where the ants start, and run on); with the default alpha a run does not
    stagnate in 300 cycles."""
    stopped, optimal = 0, 0
    for seed in range(10):
        r = simulate("PM-066", grid_side=5, alpha=5.0, beta=1.0, max_steps=300, seed=seed)
        if r.stop_reason == "absorbed":
            stopped += 1
            assert r.scalars["cycles"] <= 50 and r.scalars["stagnated"] == 1
            assert r.series["tour length spread"][-1] == pytest.approx(0.0, abs=1e-9)
            assert r.scalars["last_cycle_mean"] == pytest.approx(r.scalars["last_cycle_shortest"])
        else:
            assert r.stop_reason == "step-limit" and r.scalars["stagnated"] == 0
        optimal += int(abs(r.scalars["best_tour_length"] - analytic.ant_grid_shortest_tour(5)) < 1e-9)
    assert stopped >= 6 and optimal <= 2
    calm = simulate("PM-066", grid_side=5, max_steps=300, seed=1)
    assert calm.stop_reason == "step-limit" and calm.series["tour length spread"][-1] > 0
    # the comparison of tours ignores where a tour starts and which way round it goes
    assert same_tour(np.array([[0, 1, 2, 3], [2, 3, 0, 1], [1, 0, 3, 2]], np.int64))
    assert not same_tour(np.array([[0, 1, 2, 3], [0, 2, 1, 3]], np.int64))


def test_elitist_ants_add_trail_on_the_best_tour() -> None:
    """Sec. V-C: 'We added to the trail of each arc of the best tour a quantity
    e Q / L*'.  The kernel with and without elitist ants differs by exactly
    that on the edges of the best tour and by nothing elsewhere."""
    rng = np.random.default_rng(4)
    n, ants = 6, 6
    dist = distances(rng.random((n, 2)))
    tours = np.array([rng.permutation(n) for _ in range(ants)], np.int64)
    lengths = np.array([tour_length(dist, t) for t in tours])
    k = int(np.argmin(lengths))
    plain, elite = np.ones((n, n)), np.ones((n, n))
    lay_trail(plain, tours, lengths, 0.5, 100.0, tours[k], lengths[k], 0.0)
    lay_trail(elite, tours, lengths, 0.5, 100.0, tours[k], lengths[k], 8.0)
    extra = np.zeros((n, n))
    for s in range(n):
        a, b = tours[k, s], tours[k, (s + 1) % n]
        extra[a, b] = extra[b, a] = 8.0 * 100.0 / lengths[k]
    assert elite - plain == pytest.approx(extra, abs=1e-12)
    # through the interface: elitist ants reach the optimum of the 5 x 5 grid at least as surely
    r = simulate("PM-066", grid_side=5, elitist_ants=8, max_steps=200, seed=3, **BEST)
    assert r.scalars["best_tour_length"] == pytest.approx(analytic.ant_grid_shortest_tour(5))
