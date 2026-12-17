"""Household epidemic with two levels of mixing (PM-264): Ball, Mollison,
Scalia-Tomba, Ann. Appl. Probab. 7, 46-89 (1997).

Published numbers (caption of Fig. 2, Sec. 5.1), exact enumeration of small
households, and simulation against the limit results of Sec. 2 and 3.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy import stats

from unde import analytic
from unde.run.runner import ensemble, simulate
from unde.substrates.generators import ring
from unde.substrates.higher_order import equal_groups, gatherings

FIVE = [0.0, 0.0, 0.0, 0.0, 1.0]  # everyone lives in a household of five


def test_published_critical_global_rates_of_fig_2() -> None:
    # Fig. 2, caption: households of 5, exponential infectious period with mean 1; 'the critical
    # values of λ_G are (for each row, starting at the top) 0.6336, 0.5321, 0.3296, 0.2429'.  The
    # rows have λ_L = 0.125, 0.1875, 0.5, 1.25.
    printed = {0.125: 0.6336, 0.1875: 0.5321, 0.5: 0.3296, 1.25: 0.2429}
    for local, critical in printed.items():
        value = analytic.two_level_critical_global_rate(local, FIVE)
        assert round(value, 4) == critical
        # at the critical rate the threshold parameter of Eq. (3.14) is 1
        assert analytic.two_level_threshold(local, value, FIVE) == pytest.approx(1.0, abs=1e-12)
    # 'When the group size n = 1, the graph corresponding to R_* = 1 is constant at λ_G = 1'
    assert analytic.two_level_critical_global_rate(0.7, [1.0]) == pytest.approx(1.0)


def _modes(p: np.ndarray) -> list[int]:
    """Positions of the local maxima of a distribution on 0..n."""
    q = np.concatenate([[-1.0], p, [-1.0]])
    return [k for k in range(p.size) if q[k + 1] > q[k] and q[k + 1] > q[k + 2]]


def test_final_size_distributions_have_the_shapes_of_fig_2() -> None:
    # Fig. 2 shows, for sixteen pairs (λ_L, λ_G), the distribution of the number of cases in a
    # household of 5 after a global epidemic (Sec. 3.4: Eq. 3.12 with outside infection avoided
    # with probability exp(-λ_G z E[T_I]), z from Eq. 3.24).  The text below the figure says how
    # the shapes differ; the bar heights are not printed and are not asserted.
    panels = {0.125: [0.7, 1.0, 1.5, 2.0], 0.1875: [0.54, 1.0, 1.5, 2.0],
              0.5: [0.34, 0.4, 0.5, 1.0], 1.25: [0.25, 0.35, 0.5, 1.0]}
    shapes: dict[float, list[list[int]]] = {}
    for local, rates in panels.items():
        shapes[local] = []
        for wide in rates:
            z = analytic.two_level_final_fraction(local, wide, FIVE)
            assert 0.0 < z < 1.0  # every panel is above the critical value of its row
            pmf = analytic.household_final_size_pmf(5, 0, local, "exponential", 1.0, 2.0,
                                                    math.exp(-wide * z))
            assert float(pmf @ np.arange(6)) == pytest.approx(5.0 * z, abs=1e-9)
            shapes[local].append(_modes(pmf))
    # 'When R_L < 1 the distribution is unimodal for all values of λ_G > λ_G^crit, with the mode
    # increasing from 0 for values of λ_G just greater than λ_G^crit to n (= 5)'
    for local in (0.125, 0.1875):  # R_L = 4 λ_L = 0.5 and 0.75
        modes = shapes[local]
        assert all(len(m) == 1 for m in modes)
        assert modes[0] == [0] and modes[-1] == [5]
        assert [m[0] for m in modes] == sorted(m[0] for m in modes)
    # 'When R_L > 1 the distribution is initially bimodal as λ_G is increased from λ_G^crit, but
    # becomes unimodal with the mode either at or close to n ... (In our examples the mode is
    # always at n = 5 ...)'
    for local in (0.5, 1.25):  # R_L = 2 and 5
        modes = shapes[local]
        assert modes[0] == [0, 5] and modes[-1] == [5]


def test_published_estimates_of_the_tecumseh_example() -> None:
    # Sec. 5.1 and Table 1: households with 1..5 susceptibles (133, 189, 108, 106, 31 of them).
    # From the printed estimates of λ_L and π the source derives p_L, z, λ_G, R_G, μ and R_*.
    households = np.array([133.0, 189.0, 108.0, 106.0, 31.0])
    sizes = np.arange(1, 6)
    shares = households * sizes / float(households @ sizes)  # π_n of Eq. (3.32)
    assert float(households @ sizes) == 1414.0  # 'is 250/1414 = 0.1768'
    # the estimates are printed to four digits; a change of 5e-5 in π moves R_G = -ln(π) / z by
    # about 3.5e-4, hence the tolerance on the derived quantities
    tol = 5e-4
    cases = [("constant", 0.0423, 0.8677, 0.1592, 0.1950, 0.1775, 0.7995, 1.4145, 1.1309),
             ("gamma", 0.0446, 0.8674, 0.1605, 0.1955, 0.1775, None, 1.4102, 1.1303)]
    for period, local, escape, p_local, wide, z, r_g, mu, r_star in cases:
        phi = analytic.infectious_period_transform(local, period, 4.1, 2.0)
        assert 1.0 - phi == pytest.approx(p_local, abs=tol)
        # Eq. (3.35): z is the mean, over the households of a random individual, of the expected
        # fraction infected when outside infection is avoided with probability π
        fraction = sum(shares[n - 1] / n * analytic.household_mean_final_size(n, 0, local, period, 4.1,
                                                                             2.0, escape) for n in sizes)
        assert fraction == pytest.approx(z, abs=tol)
        rate = -math.log(escape) / (fraction * 4.1)  # from π = exp(-λ_G z E[T_I])
        assert rate == pytest.approx(wide, abs=tol)
        clump = analytic.two_level_mean_clump(local, shares, period, 4.1, 2.0)
        assert clump == pytest.approx(mu, abs=tol)
        assert analytic.two_level_threshold(local, rate, shares, period, 4.1, 2.0) == pytest.approx(
            r_star, abs=tol)
        if r_g is not None:
            assert rate * 4.1 == pytest.approx(r_g, abs=tol)
        # the fitted z is a root of Eq. (3.35) for the derived global rate
        assert analytic.two_level_final_fraction(local, rate, shares, period, 4.1, 2.0) == pytest.approx(
            fraction, abs=1e-9)
    # The source prints R_G = 0.8006 for the gamma case.  Its own λ_G = 0.1955 and E[T_I] = 4.1 give
    # 0.8016, and its μ = 1.4102 and R_* = 1.1303 give 0.8015; 0.8006 is not reproduced and is not
    # asserted (REGISTRY_ISSUES 17.F.1).


def _reed_frost_final_size(n: int, a: int, p: float) -> np.ndarray:
    """Final size distribution in a group of n susceptibles and a initial
    infectives when every ordered pair has an infectious contact independently
    with probability p: enumeration of all contact graphs."""
    people = n + a
    pairs = [(i, j) for i in range(people) for j in range(people) if i != j]
    out = np.zeros(n + 1)
    for present in itertools.product((False, True), repeat=len(pairs)):
        weight = 1.0
        for on in present:
            weight *= p if on else 1.0 - p
        reached = set(range(a))
        frontier = list(reached)
        while frontier:
            i = frontier.pop()
            for (u, v), on in zip(pairs, present, strict=True):
                if on and u == i and v not in reached:
                    reached.add(v)
                    frontier.append(v)
        out[len(reached) - a] += weight
    return out


def test_final_size_formulas_match_exact_enumeration() -> None:
    # constant infectious period: contacts of different pairs are independent with probability
    # p_L = 1 - exp(-λ_L t_I) (Sec. 3.1), so the final size can be enumerated
    local, span = 0.6, 0.8
    p = 1.0 - math.exp(-local * span)
    for n, a in ((2, 1), (3, 1), (2, 2)):
        exact = _reed_frost_final_size(n, a, p)
        pmf = analytic.household_final_size_pmf(n, a, local, "constant", span)
        assert pmf == pytest.approx(exact, abs=1e-12)
        mean = analytic.household_mean_final_size(n, a, local, "constant", span)
        assert mean == pytest.approx(float(exact @ np.arange(n + 1)), abs=1e-12)
    # exponential period, one infective and one susceptible: infection before removal has
    # probability λ_L / (λ_L + 1 / E[T_I])
    assert analytic.household_final_size_pmf(1, 1, 0.5, "exponential", 2.0)[1] == pytest.approx(0.5)
    # with two susceptibles: nobody (1/(1+2λ)), or exactly one: the first is infected (2λ/(1+2λ)),
    # and neither of the two infectives then infects the last one
    lam = 0.7
    none = 1.0 / (1.0 + 2.0 * lam)
    # after the first infection both infectives have fresh exponential periods (memoryless):
    # the last susceptible escapes if both are removed before contacting it
    one = (1.0 - none) * (1.0 / (1.0 + lam)) ** 2
    pmf = analytic.household_final_size_pmf(2, 1, lam)
    assert pmf == pytest.approx([none, one, 1.0 - none - one], abs=1e-12)
    # Eq. (3.10) is the mean of Eq. (3.12), with and without infection from outside
    for escape in (1.0, 0.8):
        for period in ("exponential", "constant", "gamma"):
            pmf = analytic.household_final_size_pmf(5, 1, 0.4, period, 1.3, 2.0, escape)
            assert pmf.sum() == pytest.approx(1.0, abs=1e-12)
            assert analytic.household_mean_final_size(5, 1, 0.4, period, 1.3, 2.0, escape) == pytest.approx(
                float(pmf @ np.arange(6)), abs=1e-12)
    # the severity transform of Eq. (3.5) at 0 is 1 and its slope is minus the mean severity,
    # which is (1 + E[T]) E[T_I] by the Wald identity used in Eq. (3.14)
    eps = 1e-6
    psi = [analytic.household_severity_transform(4, 1, x, 0.5, "gamma", 1.3, 2.0) for x in (0.0, eps)]
    assert psi[0] == pytest.approx(1.0, abs=1e-12)
    wald = (1.0 + analytic.household_mean_final_size(4, 1, 0.5, "gamma", 1.3, 2.0)) * 1.3
    assert (psi[0] - psi[1]) / eps == pytest.approx(wald, rel=1e-4)


@pytest.mark.parametrize("period", ["exponential", "constant", "gamma"])
def test_one_household_follows_the_exact_final_size_distribution(period: str) -> None:
    # a single household of five with one initial case and no global infection: the number of the
    # other four infected follows Eq. (3.12)
    runs = 4000
    out = ensemble("PM-264", equal_groups(5, 5, seed=1), {"lambda_L": 0.5, "lambda_G": 0.0,
                                                           "period": period, "period_mean": 1.2},
                   n=runs, initial=1, seed=11)
    counts = np.bincount(out.scalars["final_size"].astype(int) - 1, minlength=5)
    expected = runs * analytic.household_final_size_pmf(4, 1, 0.5, period, 1.2, 2.0)
    assert stats.chisquare(counts, expected).pvalue > 1e-3
    assert np.all(out.scalars["global_infections"] == 0)


def test_global_epidemics_have_the_size_and_probability_of_sec_3() -> None:
    # the default values (Fig. 2, λ_L = λ_G = 0.5, households of 5): R_* = 1.517
    graph = equal_groups(10_000, 5, seed=2)
    runs = 300
    out = ensemble("PM-264", graph, n=runs, initial=1, seed=5)
    fraction = out.scalars["attack_fraction"]
    assert out.scalars["threshold"][0] == pytest.approx(analytic.two_level_threshold(0.5, 0.5, FIVE))
    z = analytic.two_level_final_fraction(0.5, 0.5, FIVE)
    prob = analytic.two_level_outbreak_probability(0.5, 0.5, FIVE)
    assert out.scalars["expected_fraction"][0] == pytest.approx(z)
    assert out.scalars["outbreak_probability"][0] == pytest.approx(prob)
    # outcomes are all or nothing: nothing between 3% and 30% of the population
    big = fraction > 0.3
    assert not np.any((fraction > 0.03) & ~big)
    # probability of a global epidemic, Eq. (3.15): binomial error of the estimate
    assert abs(big.mean() - prob) < 4.0 * math.sqrt(prob * (1.0 - prob) / runs)
    # size of a global epidemic, Eq. (3.24)
    mean, sem = fraction[big].mean(), fraction[big].std(ddof=1) / math.sqrt(big.sum())
    assert abs(mean - z) < 4.0 * sem
    # the final size within a household follows the distribution with outside infection (Sec. 3.4)
    one = simulate("PM-264", equal_groups(50_000, 5, seed=3), initial=200, seed=7)
    assert one.scalars["attack_fraction"] > 0.3
    state = one.node["final_state"]
    seeded = np.flatnonzero(one.node["infection_time"] == 0.0)
    ptr, members = graph_groups(equal_groups(50_000, 5, seed=3))
    cases = np.add.reduceat((state[members] != 0).astype(int), ptr[:-1])
    untouched = np.ones(cases.size, bool)
    group_of = np.empty(50_000, np.int64)
    group_of[members] = np.repeat(np.arange(cases.size), 5)
    untouched[group_of[seeded]] = False  # households without an initial case
    counts = np.bincount(cases[untouched], minlength=6)
    escape = math.exp(-0.5 * z * 1.0)
    expected = counts.sum() * analytic.household_final_size_pmf(5, 0, 0.5, "exponential", 1.0, 2.0, escape)
    # about 9800 households: a relative frequency has a standard error of at most 0.005, and the
    # tolerance is four of them
    assert counts.sum() > 9500
    assert counts / counts.sum() == pytest.approx(expected / counts.sum(), abs=0.02)


def graph_groups(graph: object) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(graph.edge_ptr, np.int64), np.asarray(graph.edge_nodes, np.int64)  # type: ignore[attr-defined]


def test_no_global_epidemic_below_the_critical_global_rate() -> None:
    # λ_L = 0.5: critical λ_G = 0.3296 (Fig. 2).  Well below it every outbreak stays small, although
    # one infective infects R_0 = (n - 1) λ_L + λ_G = 2.2 others on average in the early phase
    graph = equal_groups(10_000, 5, seed=4)
    out = ensemble("PM-264", graph, {"lambda_G": 0.2}, n=200, initial=1, seed=9)
    assert out.scalars["threshold"][0] < 1.0 and out.scalars["expected_fraction"][0] == 0.0
    assert out.scalars["final_size"].max() < 300
    # mean number of households reached: 1 / (1 - R_*) in the branching-process limit (Sec. 3.3.1)
    r_star = analytic.two_level_threshold(0.5, 0.2, FIVE)
    groups = out.scalars["groups_infected"]
    assert abs(groups.mean() - 1.0 / (1.0 - r_star)) < 4.0 * groups.std(ddof=1) / math.sqrt(groups.size)
    # unequal households: Eq. (3.31) weighs the household sizes by the share of individuals in them
    shares = [0.2, 0.3, 0.5]
    mixed = gatherings(6000, shares, seed=1)
    realised = mixed.size_shares()
    one = simulate("PM-264", mixed, {"lambda_G": 0.9}, initial=1, seed=1)
    assert one.scalars["threshold"] == pytest.approx(analytic.two_level_threshold(0.5, 0.9, realised))


def test_great_circle_model_on_a_ring() -> None:
    # Sec. 2.2-2.3: individuals on a ring, local links to the two neighbours with probability p_L,
    # global links between all pairs with probability p_G; constant infectious period (independent
    # links).  R_* = N p_G (1 + p_L) / (1 - p_L); a large outbreak has probability and relative size ζ.
    n, span = 4000, 1.0
    p_local, r_g = 0.5, 0.8  # R_* = 0.8 * 3 = 2.4 although R_G < 1
    local = -math.log(1.0 - p_local) / span
    wide = r_g / span  # p_G = 1 - exp(-λ_G t_I / N), so N p_G = 0.8 up to O(1/N)
    p_global = 1.0 - math.exp(-wide * span / n)
    assert analytic.great_circle_threshold(n, p_local, p_global) == pytest.approx(2.4, rel=1e-3)
    zeta = analytic.great_circle_outbreak_fraction(n, p_local, p_global)
    runs = 300
    out = ensemble("PM-264", ring(n), {"lambda_L": local, "lambda_G": wide, "period": "constant",
                                       "period_mean": span}, n=runs, initial=1, seed=13)
    fraction = out.scalars["final_size"] / n
    big = fraction > 0.3
    assert not np.any((fraction > 0.05) & ~big)
    assert abs(big.mean() - zeta) < 4.0 * math.sqrt(zeta * (1.0 - zeta) / runs)
    assert abs(fraction[big].mean() - zeta) < 4.0 * fraction[big].std(ddof=1) / math.sqrt(big.sum())
    # without global links the outbreak is a run of neighbours: mean size (1 + p_L) / (1 - p_L)
    alone = ensemble("PM-264", ring(n), {"lambda_L": local, "lambda_G": 0.0, "period": "constant",
                                         "period_mean": span}, n=2000, initial=1, seed=17)
    size = alone.scalars["final_size"]
    assert abs(size.mean() - 3.0) < 4.0 * size.std(ddof=1) / math.sqrt(size.size)


def test_limits_end_a_run() -> None:
    graph = equal_groups(5000, 5, seed=6)
    done = simulate("PM-264", graph, initial=50, seed=1)
    assert done.stop_reason == "absorbed"
    assert done.series["I"][-1] == 0 and done.series["S"][-1] + done.series["R"][-1] == 5000
    assert np.all(done.series["S"] + done.series["I"] + done.series["R"] == 5000)
    assert np.all(np.diff(done.series["S"]) <= 0) and np.all(np.diff(done.series["R"]) >= 0)
    assert done.scalars["final_size"] == 5000 - done.series["S"][-1]
    assert done.scalars["local_infections"] + done.scalars["global_infections"] + 50 == done.scalars["final_size"]
    cut = simulate("PM-264", graph, initial=50, seed=1, max_time=3.0)
    assert cut.stop_reason == "time-limit" and cut.t[-1] == 3.0 and cut.series["I"][-1] > 0
    short = simulate("PM-264", graph, initial=50, seed=1, max_steps=4)
    assert short.stop_reason == "step-limit" and short.t[-1] == pytest.approx(1.0)
    # the same seed gives the same run
    again = simulate("PM-264", graph, initial=50, seed=1)
    assert np.array_equal(again.node["final_state"], done.node["final_state"])
    with pytest.raises(ValueError, match="exactly one group"):
        from unde.substrates.higher_order import random_groups

        simulate("PM-264", random_groups(100, 30, 4, seed=1), initial=1)
