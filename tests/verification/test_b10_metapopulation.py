"""PM-399, the recurrent-mobility metapopulation.

Checked against D. Balcan and A. Vespignani, 'Phase transitions in
contagion processes mediated by recurrent mobility patterns', Nature
Physics 7 (2011) 581-586 (arXiv 1103.4874v1).
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_metapopulation import (
    metapopulation_at_home,
    metapopulation_attack_rate,
    metapopulation_commuting_rate,
    metapopulation_critical_ratio,
    metapopulation_home_population,
    metapopulation_invasion_number,
    metapopulation_matrix,
    metapopulation_moments,
    metapopulation_seeds,
    metapopulation_structure,
    metapopulation_visitors,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-399")

PEOPLE, R0, RATIO = 1000.0, 1.1, 0.1


def _poisson_moments(mean: float = 6.0) -> tuple[float, float, float, float]:
    """The four moments of a Poisson network's degrees, the source's homogeneous case."""
    rng = np.random.default_rng(7)
    return metapopulation_moments(rng.poisson(mean, 200000) + 1)


def test_the_stationary_populations_balance_the_commuting() -> None:
    """Eqs. 1-2: with people leaving at sigma and coming home at 1 / tau, a town holds its own
    people in the proportion 1 / (1 + sigma tau) and has sent the rest out."""
    mean, second = 6.0, 42.0
    sigma, tau = 0.3, 1.0 / 3.0
    for degree in (3.0, 6.0, 20.0):
        home = metapopulation_at_home(PEOPLE, degree, mean, sigma, tau)
        total = metapopulation_home_population(PEOPLE, degree, mean)
        assert abs(home - total / (1.0 + sigma * tau)) < 1e-9
        # everyone is somewhere: the people at home plus the people out equal the population
        neighbours = [4.0, 7.0, 11.0]
        away = sum(metapopulation_visitors(
            PEOPLE, degree, mean,
            metapopulation_commuting_rate(sigma, degree, other, mean, second), sigma, tau)
            * degree / len(neighbours) for other in neighbours)
        rates = sum(metapopulation_commuting_rate(sigma, degree, other, mean, second)
                    for other in neighbours) * degree / len(neighbours)
        assert abs(away - home * rates * tau) < 1e-9
    # Eq. 10 shares the rate out in proportion to the neighbour's degree
    big = metapopulation_commuting_rate(sigma, 6.0, 20.0, mean, second)
    small = metapopulation_commuting_rate(sigma, 6.0, 5.0, mean, second)
    assert abs(big / small - 4.0) < 1e-12
    # and the run keeps that share of people away from home
    run = simulate(M, None, {}, seed=1, max_steps=40)
    away_series = np.asarray(run.series["people away from home"])
    residents = float(np.asarray(run.node["residents"]).sum())
    assert abs(float(away_series[-5:].mean()) / residents
               - run.scalars["predicted_share_away"]) < 0.002
    # which is the ratio of commuting to return, once Eq. 10's own sum over the neighbours is
    # taken into account
    effective = RATIO / (1.0 + run.scalars["mean_degree"] / run.scalars["second_moment"])
    assert abs(run.scalars["predicted_share_away"] - effective / (1.0 + effective)) < 0.005


def test_the_invasion_number_is_the_largest_eigenvalue_of_the_matrix() -> None:
    """Eqs. 13-15: the invasion branching process has a 2x2 next-generation matrix, and R* of
    Eq. 4 is its largest eigenvalue."""
    moments = _poisson_moments()
    matrix = metapopulation_matrix(PEOPLE, R0, RATIO, *moments)
    largest = float(np.linalg.eigvals(matrix).real.max())
    direct = metapopulation_invasion_number(PEOPLE, R0, RATIO, *moments)
    assert abs(largest - direct) < 1e-9 * abs(direct)
    # F of Eq. 15 carries everything the threshold takes from the network's shape
    mean, second, third, fourth = moments
    assert abs(metapopulation_structure(*moments)
               - (third - second + np.sqrt(fourth - third) * np.sqrt(second - mean))
               / (mean * second)) < 1e-12
    # the critical ratio is where R* passes one, from either side
    critical = metapopulation_critical_ratio(PEOPLE, R0, *moments)
    assert abs(metapopulation_invasion_number(PEOPLE, R0, critical, *moments) - 1.0) < 1e-9
    assert metapopulation_invasion_number(PEOPLE, R0, 0.5 * critical, *moments) < 1.0
    assert metapopulation_invasion_number(PEOPLE, R0, 2.0 * critical, *moments) > 1.0
    # below the local threshold nothing travels at all, whatever the commuting
    assert metapopulation_invasion_number(PEOPLE, 0.9, 10.0, *moments) == 0.0
    assert metapopulation_critical_ratio(PEOPLE, 0.9, *moments) == float("inf")
    # the attack rate and the seeds of Eq. 11 are the two ingredients of the branching ratio
    assert abs(metapopulation_attack_rate(R0) - 2.0 * (R0 - 1.0) / R0**2) < 1e-12
    assert metapopulation_attack_rate(1.0) == 0.0
    seeds = metapopulation_seeds(PEOPLE, R0, RATIO, 6.0, 8.0, mean, second)
    assert seeds > 0.0
    assert abs(metapopulation_seeds(PEOPLE, R0, RATIO, 8.0, 6.0, mean, second) - seeds) < 1e-12


def test_the_contagion_stays_put_below_the_threshold_and_spreads_above_it() -> None:
    """Fig. 4: the number of invaded towns jumps at the commuting ratio where R* passes one."""
    reference = simulate(M, None, {}, seed=1, max_steps=5)
    critical = reference.scalars["critical_ratio"]
    tau = M.param("return").default
    quiet = simulate(M, None, {"commuting": 0.3 * critical / tau}, seed=1)
    busy = simulate(M, None, {"commuting": 3.0 * critical / tau}, seed=1)
    assert quiet.scalars["invasion_number"] < 1.0 < busy.scalars["invasion_number"]
    assert quiet.scalars["spreads_globally"] is False
    assert busy.scalars["spreads_globally"] is True
    assert quiet.scalars["subpopulations_invaded"] <= 3
    assert busy.scalars["subpopulations_invaded"] > 0.5 * busy.scalars["subpopulations"]
    assert busy.scalars["share_of_people_infected"] > 20.0 * quiet.scalars[
        "share_of_people_infected"]
    # and where it does spread, the share of people it reaches is the attack rate of the
    # local SIR epidemic, because almost every town has its own outbreak
    flooded = simulate(M, None, {"commuting": 1.0}, seed=1)
    assert abs(flooded.scalars["share_of_people_infected"]
               - flooded.scalars["predicted_attack_rate"]) < 0.02
    assert flooded.scalars["subpopulations_with_a_case"] == flooded.scalars["subpopulations"]


def test_nobody_leaves_home_when_the_commuting_is_switched_off() -> None:
    """With no commuting the contagion cannot leave the town it started in, however large R_0
    is: that is the control the source's phase diagram offers."""
    run = simulate(M, None, {}, seed=1, variant="no_commuting")
    assert float(np.asarray(run.series["people away from home"]).max()) == 0.0
    assert run.scalars["subpopulations_with_a_case"] == 1
    assert run.scalars["invasion_number"] == 0.0
    assert run.scalars["commuting_ratio"] == 0.0
    assert run.stop_reason == "the contagion has died out"
    # the one town it started in still has its own epidemic
    ever = np.asarray(run.node["ever_infected"])
    assert float(ever.max()) > 20.0
    assert int((ever > 0).sum()) == 1


def test_a_heavy_tailed_network_spreads_the_contagion_further() -> None:
    """Fig. 3: a network with a heavy-tailed degree distribution has a lower threshold than a
    homogeneous one, because the high moments of the degree distribution enter R*."""
    poisson = simulate(M, None, {}, seed=1, max_steps=5)
    heavy = simulate(M, None, {}, seed=1, max_steps=5, variant="heavy_tailed")
    assert heavy.scalars["critical_ratio"] < poisson.scalars["critical_ratio"]
    # it is the spread of degrees that does it, not the mean, which is in fact smaller here
    assert heavy.scalars["mean_degree"] < poisson.scalars["mean_degree"]
    assert (heavy.scalars["second_moment"] / heavy.scalars["mean_degree"] ** 2
            > poisson.scalars["second_moment"] / poisson.scalars["mean_degree"] ** 2)
    degrees = np.asarray(heavy.node["degree"])
    assert float(degrees.max()) > 3.0 * float(degrees.mean())
    # the populations follow the degrees, as the source assumes
    residents = np.asarray(heavy.node["residents"])
    assert abs(float(np.corrcoef(degrees, residents)[0, 1]) - 1.0) < 1e-6
