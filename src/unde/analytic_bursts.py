"""Closed forms for the network of spiking neurons of Izhikevich (2003,
PM-121) and for the SEIZ model of Jin et al. (2013, PM-165).
:mod:`unde.analytic` re-exports the functions.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["izhikevich_rest_potential", "izhikevich_threshold_current", "seiz_adoption_logistic",
           "seiz_exposed_ratio", "seiz_skeptic_logistic"]


def izhikevich_rest_potential(b: float, current: float = 0.0) -> float:
    """The resting potential (mV) of one neuron of Izhikevich's model with a
    constant input ``current``: the lower root of
    0.04 v^2 + (5 - b) v + 140 + I = 0, which is Eqs. 1-2 with both derivatives
    zero (u = b v).  -70 mV for b = 0.2 and no input; the source says 'between
    -70 and -60 mV depending on the value of b'.  Raises ``ValueError`` when
    the input is too strong for a resting state to exist.

    Own algebra from Eqs. 1-2; the source gives no formula.
    """
    disc = (5.0 - b) ** 2 - 0.16 * (140.0 + current)
    if disc < 0:
        raise ValueError("no resting state: the input is above (5 - b)^2 / 0.16 - 140")
    return (-(5.0 - b) - math.sqrt(disc)) / 0.08


def izhikevich_threshold_current(a: float, b: float) -> float:
    """The constant input above which one neuron of Izhikevich's model (Eqs.
    1-2) has no stable resting state and fires repeatedly.

    For b < a the resting state disappears where it meets the unstable one
    (saddle-node): I = (5 - b)^2 / 0.16 - 140.  For b > a it loses its
    stability earlier (Andronov-Hopf, as the source says), where
    0.08 v + 5 = a: I = -(0.04 v^2 + (5 - b) v + 140) at v = (a - 5) / 0.08.
    Own algebra from the equations (trace and determinant of the matrix of
    derivatives at the resting state); the source states only which of the two
    cases applies.  The value is for the differential equations; the source's
    program advances them in steps of 0.5 and 1 ms, which shifts it slightly.
    """
    if b < a:
        return (5.0 - b) ** 2 / 0.16 - 140.0
    v = (a - 5.0) / 0.08
    return -(0.04 * v * v + (5.0 - b) * v + 140.0)


def seiz_exposed_ratio(contact_rate: float, skeptic_contact_rate: float, exposed_contact_rate: float,
                       incubation_rate: float, adoption_probability: float,
                       skeptic_probability: float) -> float:
    """R_SI = [(1 - p) beta + (1 - l) b] / (rho + epsilon), Eq. 3 of Jin et al.
    (2013): the rates into the exposed compartment over the rates out of it."""
    out = exposed_contact_rate + incubation_rate
    if not out > 0:
        raise ValueError("rho + epsilon must be positive")
    return (((1.0 - adoption_probability) * contact_rate
             + (1.0 - skeptic_probability) * skeptic_contact_rate) / out)


def _logistic(t: ArrayLike, start: float, capacity: float, rate: float) -> NDArray[np.float64]:
    """Solution of dx/dt = rate x (1 - x / capacity) from x(0) = start."""
    t = np.asarray(t, np.float64)
    if start <= 0 or capacity <= 0:
        return np.full(t.shape, max(start, 0.0))
    # written with a decaying exponential so that large times do not overflow
    return np.asarray(capacity / (1.0 + (capacity / start - 1.0) * np.exp(-rate * t)), np.float64)


def seiz_skeptic_logistic(t: ArrayLike, skeptic_contact_rate: float, skeptic_probability: float,
                          susceptible_0: float, skeptic_0: float, population: float) -> NDArray[np.float64]:
    """Z(t) of the SEIZ model when the contact rate with the infected (beta) is 0.

    Then Eqs. 2a and 2d of Jin et al. involve S and Z only, Z + l S keeps its
    value C = Z(0) + l S(0), and dZ/dt = (b C / N) Z (1 - Z / C): a logistic
    curve.  S(t) = (C - Z(t)) / l.  Own derivation from Eq. 2.
    """
    capacity = skeptic_0 + skeptic_probability * susceptible_0
    return _logistic(t, skeptic_0, capacity, skeptic_contact_rate * capacity / population)


def seiz_adoption_logistic(t: ArrayLike, contact_rate: float, susceptible_0: float,
                           infected_0: float) -> NDArray[np.float64]:
    """I(t) of the SEIZ model when everyone who meets an infected individual
    adopts at once (p = 1) and there are neither skeptics nor exposed
    individuals: dI/dt = beta (N - I) I / N with N = S(0) + I(0), a logistic
    curve.  Own derivation from Eq. 2 of Jin et al."""
    return _logistic(t, infected_0, susceptible_0 + infected_0, contact_rate)
