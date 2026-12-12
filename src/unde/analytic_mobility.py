"""Closed-form and exact results for three models: exploration and
preferential return (PM-250), payment-system gridlock (PM-255) and the
Bornholdt-Rohlf adaptive threshold network (PM-211).  The functions are
re-exported by :mod:`unde.analytic`.

Each function says whether its result is exact, a formula of the source, or
a fit the source reports.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from .substrates.static import StaticGraph

Floats = NDArray[np.float64]

__all__ = [
    "exploration_return_exponents", "exploration_return_locations_distribution",
    "exploration_return_mean_locations", "payment_deposit_moments", "payment_mean_cascade_length",
    "payment_time_scales", "threshold_network_evolved_connectivity", "threshold_network_frozen_share",
]


# -------------------------------------- exploration and preferential return
def exploration_return_locations_distribution(moves: int, rho: float, gamma: float) -> Floats:
    """Exact distribution of the number of distinct locations S after ``moves``
    moves of the exploration and preferential return model (Song, Koren, Wang,
    Barabási 2010, Eq. 3): entry s is P(S = s).  S starts at 1 and rises by one
    with probability rho S^-gamma at every move, whatever the waiting times and
    jump lengths, so its distribution follows from that chain alone.  Own
    remark (the source gives only the scaling S ~ n^(1/(1+gamma)))."""
    n = int(moves)
    if n < 0 or not 0.0 < rho <= 1.0 or gamma < 0.0:
        raise ValueError("need moves >= 0, 0 < rho <= 1 and gamma >= 0")
    p = np.zeros(n + 2)
    p[1] = 1.0
    new = np.zeros(n + 2)
    new[1:] = rho * np.arange(1, n + 2, dtype=float) ** (-gamma)
    for _ in range(n):
        gained = p * new
        p = p - gained
        p[1:] += gained[:-1]
    return p


def exploration_return_mean_locations(moves: int, rho: float, gamma: float) -> float:
    """Exact mean number of distinct locations after ``moves`` moves (the mean
    of :func:`exploration_return_locations_distribution`).  For many moves it
    approaches ((1 + gamma) rho n)^(1/(1+gamma)), the solution of
    dS/dn = rho S^-gamma."""
    p = exploration_return_locations_distribution(moves, rho, gamma)
    return float(np.dot(p, np.arange(p.size)))


def exploration_return_exponents(rho: float, gamma: float, wait_exponent: float) -> dict[str, float]:
    """Scaling exponents the source derives for long times (Song et al. 2010):

    * ``locations_per_move``: S ~ n^(1/(1+gamma)), n the number of moves;
    * ``locations_in_time``: S(t) ~ t^mu with mu = beta/(1+gamma) (Eq. 5; beta
      is the waiting-time exponent, and the result needs beta <= 1);
    * ``visit_rank``: the k-th most visited location is visited with frequency
      f_k ~ k^-zeta, zeta = 1 + gamma for gamma > 0 and 1 - rho for gamma = 0
      (Eq. 6).

    For gamma > 0 the exponents are reached slowly: the share of exploring
    moves, rho S^-gamma, must be small."""
    if not 0.0 < rho <= 1.0 or gamma < 0.0 or wait_exponent <= 0.0:
        raise ValueError("need 0 < rho <= 1, gamma >= 0 and a positive waiting-time exponent")
    return {"locations_per_move": 1.0 / (1.0 + gamma),
            "locations_in_time": min(wait_exponent, 1.0) / (1.0 + gamma),
            "visit_rank": 1.0 + gamma if gamma > 0.0 else 1.0 - rho}


# ------------------------------------------------- payment-system gridlock
def payment_mean_cascade_length(share_paid_on_arrival: float) -> float:
    """Mean length of a settlement cascade in the quasi-steady state,
    1/P(E) - 1, where P(E) is the probability that an arriving instruction
    finds its bank with funds (Beyeler, Glass, Bech, Soramäki, Eq. 16).  It
    states that queued instructions are released as fast as they are queued;
    the mean is over all instructions paid on arrival, those that release
    nothing included."""
    p = float(share_paid_on_arrival)
    if not 0.0 < p <= 1.0:
        raise ValueError("the share of instructions paid on arrival must lie in (0, 1]")
    return 1.0 / p - 1.0


def payment_deposit_moments(graph: StaticGraph, deposits_per_link: float) -> tuple[Floats, Floats]:
    """Mean and variance of every bank's deposits in equilibrium when no bank
    ever runs out of funds.  Each unit of deposit then moves on its own, at the
    rate 1/d0, to a uniformly drawn neighbour of the bank that holds it, so on
    a connected network the units are spread multinomially with probabilities k_i / (2 M): mean d0 k_i and variance
    d0 k_i (1 - k_i / (2 M)), M being the number of links.  Exact (own remark);
    for a bank with a small share of the links this is the Poisson law of the
    source's Eq. A.1, with variance d0 k_i.  Holds for any connected network
    (time is continuous, so a bipartite network makes no difference)."""
    degree = np.diff(np.asarray(graph.indptr, np.int64)).astype(float)
    total = float(degree.sum())
    mean = float(deposits_per_link) * degree
    return mean, mean * (1.0 - degree / total)


def payment_time_scales(deposits_per_link: float, liquidity: float) -> dict[str, float]:
    """The two characteristic times of the model without a liquidity market
    (source, Secs. 2.3 and 5): the time for a bank's net position to return to
    zero, about sqrt(d0), and the time a bank can pay from its initial balance
    before it has to queue, l.  The source sees congestion when the second is
    not large compared with the first (l of 100 and below for d0 = 10 000)."""
    return {"return_time": math.sqrt(float(deposits_per_link)), "depletion_time": float(liquidity)}


# ------------------------------- Bornholdt-Rohlf adaptive threshold network
def threshold_network_evolved_connectivity(n_nodes: float) -> float:
    """Average number of links per node to which the rewiring settles, by the
    fit of Bornholdt and Rohlf (2000, Eq. 4): 2 + 12.4 N^-0.47 (the source
    gives c = 12.4 +- 0.5 and delta = 0.47 +- 0.01, from N = 30 to 1024)."""
    return float(2.0 + 12.4 * float(n_nodes) ** -0.47)


def threshold_network_frozen_share(connectivity: float, n_nodes: float) -> float:
    """Share of nodes that keep one state along the attractor of a random
    threshold network with K links per node, by the fit of Bornholdt and Rohlf
    (2000, Eqs. 5-7): (1 + tanh(-alpha (K - K0))) / 2 with K0 = 2 + 3.30 N^-0.34
    and alpha = 0.14 N^0.41."""
    n = float(n_nodes)
    k0 = 2.0 + 3.30 * n ** -0.34
    alpha = 0.14 * n ** 0.41
    return 0.5 * (1.0 + math.tanh(-alpha * (float(connectivity) - k0)))
