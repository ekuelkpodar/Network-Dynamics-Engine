"""Closed forms for the recurrent-mobility metapopulation of PM-399
(D. Balcan and A. Vespignani, 'Phase transitions in contagion
processes mediated by recurrent mobility patterns', Nature Physics 7
(2011) 581-586).

A network of subpopulations, one at each node.  People commute to
neighbouring subpopulations at a per capita rate sigma and come home
at a rate 1 / tau, so a person always remembers where they live; the
only number the mobility contributes is the ratio rho = sigma tau.
Inside each subpopulation an SIR epidemic runs with reproductive
number R_0.

Whether the contagion spreads across the network is a second
threshold on top of the local one.  Treating the invasion of
subpopulations as a branching process gives a 2x2 next-generation
matrix (Eq. 14) whose largest eigenvalue R* (Eq. 4) must exceed one.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


def metapopulation_moments(degrees: NDArray[np.int64] | NDArray[np.float64]
                           ) -> tuple[float, float, float, float]:
    """The first four moments of the degree distribution, which is all R* needs of it."""
    k = np.asarray(degrees, dtype=np.float64)
    return float(k.mean()), float((k**2).mean()), float((k**3).mean()), float((k**4).mean())


def metapopulation_home_population(people: float, degree: float, mean_degree: float) -> float:
    """N_k = N k / <k>, the population of a subpopulation of degree k."""
    return float(people * degree / mean_degree)


def metapopulation_commuting_rate(sigma: float, origin: float, destination: float,
                                  mean_degree: float, second_moment: float) -> float:
    """sigma_kk' of Eq. 10, the rate at which one person of a node of degree k commutes to a
    particular neighbour of degree k'."""
    return float(sigma * mean_degree * destination
                 / ((mean_degree + second_moment) * origin))


def metapopulation_at_home(people: float, degree: float, mean_degree: float, sigma: float,
                           tau: float) -> float:
    """N_kk of Eq. 1, how many of a subpopulation's own people are at home at any moment."""
    return float(people * degree / (mean_degree * (1.0 + sigma * tau)))


def metapopulation_visitors(people: float, degree: float, mean_degree: float,
                            commuting_rate: float, sigma: float, tau: float) -> float:
    """N_kk' of Eq. 2, how many of them are standing in a given neighbour."""
    return float(people * degree * commuting_rate * tau
                 / (mean_degree * (1.0 + sigma * tau)))


def metapopulation_attack_rate(reproduction: float) -> float:
    """alpha, the share of a subpopulation an outbreak takes, near the local threshold."""
    if reproduction <= 1.0:
        return 0.0
    return float(2.0 * (reproduction - 1.0) / reproduction**2)


def metapopulation_seeds(people: float, reproduction: float, ratio: float, origin: float,
                         destination: float, mean_degree: float, second_moment: float) -> float:
    """lambda_k'k of Eq. 11, the number of infectious seeds one invaded subpopulation sends to
    a given neighbour, counting both the visits out and the visits home."""
    return float(2.0 * people * (reproduction - 1.0) * ratio * (origin + destination)
                 / (reproduction**2 * second_moment
                    * (1.0 + mean_degree / second_moment + ratio)))


def metapopulation_structure(mean_degree: float, second: float, third: float,
                             fourth: float) -> float:
    """F of Eq. 15, everything the invasion threshold takes from the network's shape."""
    return float((third - second + math.sqrt(max(fourth - third, 0.0))
                  * math.sqrt(max(second - mean_degree, 0.0))) / (mean_degree * second))


def metapopulation_matrix(people: float, reproduction: float, ratio: float, mean_degree: float,
                          second: float, third: float, fourth: float) -> NDArray[np.float64]:
    """G of Eq. 14, the next-generation matrix of the invasion branching process."""
    scale = (2.0 * people * (reproduction - 1.0) ** 2 * ratio
             / (reproduction**2 * second * mean_degree
                * (1.0 + mean_degree / second + ratio)))
    return np.asarray(scale * np.array([[third - second, second - mean_degree],
                                        [fourth - third, third - second]]), dtype=np.float64)


def metapopulation_invasion_number(people: float, reproduction: float, ratio: float,
                                   mean_degree: float, second: float, third: float,
                                   fourth: float) -> float:
    """R* of Eq. 4, the largest eigenvalue of G: how many subpopulations each invaded one
    passes the contagion to."""
    if reproduction <= 1.0 or ratio <= 0.0:
        return 0.0
    return float(2.0 * people * (reproduction - 1.0) ** 2 * ratio
                 / (reproduction**2 * (1.0 + mean_degree / second + ratio))
                 * metapopulation_structure(mean_degree, second, third, fourth))


def metapopulation_critical_ratio(people: float, reproduction: float, mean_degree: float,
                                  second: float, third: float, fourth: float) -> float:
    """The rho = sigma tau at which R* = 1: below it the contagion stays where it started."""
    if reproduction <= 1.0:
        return float("inf")
    weight = (2.0 * people * (reproduction - 1.0) ** 2 / reproduction**2
              * metapopulation_structure(mean_degree, second, third, fourth))
    offset = 1.0 + mean_degree / second
    if weight <= 1.0:
        return float("inf")               # no amount of commuting can carry it
    return float(offset / (weight - 1.0))
