"""Closed forms for the two-factor worm model of Zou, Gong and Towsley (2002,
PM-100).  :mod:`unde.analytic` re-exports the functions.

The arguments are those of the model's parameters: ``infection_rate`` is the
source's beta0 N and ``immunisation_rate`` its mu N, both per unit of time.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["worm_infection_rate", "worm_no_removal_infected", "worm_peak_susceptible",
           "worm_simple_epidemic", "worm_susceptible_given_removed"]

Arr = NDArray[np.float64]


def worm_simple_epidemic(t: ArrayLike, hosts: float, infected_0: float, infection_rate: float) -> Arr:
    """Infected hosts J(t) of the classical simple epidemic model, the source's
    Eq. (1), dJ/dt = beta J (N - J) with beta N = ``infection_rate``:

        J(t) = N / (1 + (N / J0 - 1) exp(-beta N t)).

    The source gives the equation; its solution, the logistic curve, is
    standard algebra.  It is the two-factor model with eta = 0, gamma = 0 and
    mu = 0 (the source, Section 6)."""
    return worm_no_removal_infected(t, hosts, infected_0, infection_rate, 0.0)


def worm_no_removal_infected(t: ArrayLike, hosts: float, infected_0: float, infection_rate: float,
                             immunisation_rate: float) -> Arr:
    """Infected hosts J(t) of the two-factor model without removal of infectious
    hosts (gamma = 0) and with a constant infection rate (eta = 0), starting
    from J0 infectious hosts and N - J0 susceptible ones.

    Then J = I, and Eqs. (8) and (15) read dS/dt = -(beta + mu) S J and
    dJ/dt = beta S J, so S + k J is constant with k = 1 + mu/beta, and J
    follows a logistic curve that ends at C / k, where C = N - J0 + k J0:

        J(t) = (C/k) / (1 + (C / (k J0) - 1) exp(-beta C t)).

    The hosts immunised while susceptible are Q = (mu/beta) (J - J0).  Own
    algebra from the source's equations; with mu = 0 it is the solution of the
    source's Eq. (1).  Without removal the two readings of the immunisation
    term (driven by the infected or by the infectious hosts) are the same."""
    if not (hosts > 0 and 0 < infected_0 <= hosts and infection_rate > 0 and immunisation_rate >= 0):
        raise ValueError("needs hosts > 0, 0 < infected_0 <= hosts, infection_rate > 0 and "
                         "immunisation_rate >= 0")
    k = 1.0 + immunisation_rate / infection_rate
    c = hosts - infected_0 + k * infected_0
    time = np.asarray(t, np.float64)
    return np.asarray((c / k) / (1.0 + (c / (k * infected_0) - 1.0) * np.exp(-infection_rate / hosts * c * time)))


def worm_infection_rate(infectious: ArrayLike, hosts: float, infection_rate: float,
                        sensitivity: float) -> Arr:
    """beta(t) N = beta0 N (1 - I/N)^eta, the source's Eq. (16): the infection
    rate when ``infectious`` hosts are scanning."""
    share = 1.0 - np.asarray(infectious, np.float64) / hosts
    return np.asarray(infection_rate * share ** sensitivity)


def worm_peak_susceptible(infectious: float, hosts: float, infection_rate: float, removal_rate: float,
                          sensitivity: float) -> float:
    """The number of susceptible hosts at the moment the infectious hosts are
    most numerous: S(tc) = gamma / beta(tc), from the source's Eq. (18),
    dI/dt = [beta(t) S - gamma] I.  ``infectious`` is the number of infectious
    hosts at that moment.  With eta = 0 it is the relative removal rate
    rho = gamma / beta of the source's Eq. (6)."""
    rate = float(worm_infection_rate(infectious, hosts, infection_rate, sensitivity))
    if not rate > 0:
        raise ValueError("the infection rate is 0: the infectious hosts never increase")
    return removal_rate * hosts / rate


def worm_susceptible_given_removed(removed: ArrayLike, susceptible_0: float, hosts: float,
                                   infection_rate: float, removal_rate: float,
                                   immunisation_rate: float = 0.0) -> Arr:
    """Susceptible hosts as a function of the hosts R removed after infection,
    for a constant infection rate (eta = 0) and gamma > 0, when susceptible
    hosts are immunised in proportion to the infectious hosts (dQ/dt = mu S I,
    the model's ``infectious`` reading) or not at all (mu = 0, the
    Kermack-McKendrick model of the source's Eq. 5).

    Dividing dS/dt = -(beta + mu) S I by dR/dt = gamma I gives

        S = S0 exp(-(beta + mu) R / gamma)        (R counted from the start),

    and Q = mu/(beta + mu) (S0 - S).  Own algebra from the source's equations;
    for mu = 0 it is the classical relation of the Kermack-McKendrick model."""
    if not removal_rate > 0:
        raise ValueError("needs a removal rate above 0")
    r = np.asarray(removed, np.float64)
    return np.asarray(susceptible_0 * np.exp(-(infection_rate + immunisation_rate) / hosts * r / removal_rate))
