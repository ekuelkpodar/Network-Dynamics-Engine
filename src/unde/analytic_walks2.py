"""Closed-form results for three walk models: extreme events of random
walkers (PM-204), fractional diffusion (PM-033) and self-avoiding walks
(PM-168).  The functions are re-exported by :mod:`unde.analytic`.

Each function states the assumption under which its result holds.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .substrates.static import StaticGraph

Floats = NDArray[np.float64]

__all__ = [
    "attrition_length_mean", "attrition_length_scale", "extreme_event_probability",
    "extreme_event_recurrence_time", "fractional_degree", "fractional_global_time",
    "fractional_return_probability", "fractional_ring_transition", "fractional_transition_matrix",
    "fractional_walk_stationary", "saw_connective_constant", "saw_loop_parameter",
    "self_intersection_length_mean", "self_intersection_survival", "walker_load_moments",
]


# ------------------------------------------------ extreme events of walkers
def walker_load_moments(graph: StaticGraph, walkers: int) -> tuple[Floats, Floats]:
    """Mean and variance of the number of walkers on every node when
    ``walkers`` independent random walkers are in the stationary state of an
    undirected connected network: W K / 2E and W (K / 2E)(1 - K / 2E)
    (Kishore, Santhanam, Amritkar 2011, Eq. 4).  Exact."""
    p = graph.out_degree / float(graph.out_degree.sum())
    return np.asarray(walkers * p, np.float64), np.asarray(walkers * p * (1.0 - p), np.float64)


def extreme_event_probability(degree: Any, n_links: int, walkers: int, m: float) -> Floats:
    """F(K): the probability that a node of degree K holds more than
    q = <f> + m sigma walkers at a given step, with <f> = W K / 2E and
    sigma^2 = W (K / 2E)(1 - K / 2E), for W independent walkers in the
    stationary state on a network with E links (Kishore, Santhanam, Amritkar
    2011, Eq. 8 with a fixed number of walkers, which is their Eq. 9).  It is
    the upper tail of a binomial distribution, summed from floor(q) + 1.  Exact."""
    from scipy.stats import binom

    k = np.asarray(degree, np.float64)
    p = k / (2.0 * n_links)
    q = walkers * p + m * np.sqrt(walkers * p * (1.0 - p))
    return np.asarray(binom.sf(np.floor(q), walkers, p), np.float64)


def extreme_event_recurrence_time(degree: Any, n_links: int, walkers: int, m: float) -> Floats:
    """Mean number of steps between two extreme events on a node of degree K,
    1 / F(K) (Kishore, Santhanam, Amritkar 2011, text below Eq. 10).  It treats
    the events at one node as uncorrelated in time, which the source assumes;
    the mean itself holds for any stationary sequence."""
    with np.errstate(divide="ignore"):
        return np.asarray(1.0 / extreme_event_probability(degree, n_links, walkers, m), np.float64)


# ------------------------------------------------------ fractional diffusion
def fractional_degree(graph: StaticGraph, gamma: float) -> Floats:
    """k_i^(gamma) = (L^gamma)_ii, the fractional degree of every node
    (Riascos, Mateos 2014, below Eq. 6)."""
    from .engines.walk_weights import fractional_laplacian

    return np.asarray(np.diag(fractional_laplacian(graph, gamma)).copy(), np.float64)


def fractional_transition_matrix(graph: StaticGraph, gamma: float) -> Floats:
    """w_(i->j) = delta_ij - (L^gamma)_ij / (L^gamma)_ii, the transition matrix
    of the fractional random walk (Riascos, Mateos 2014, Eq. 6).  Dense."""
    from .engines.walk_weights import fractional_laplacian

    lg = fractional_laplacian(graph, gamma)
    return np.asarray(np.eye(graph.n_nodes) - lg / np.diag(lg)[:, None], np.float64)


def fractional_walk_stationary(graph: StaticGraph, gamma: float) -> Floats:
    """Stationary density of the fractional random walk, k_i^(gamma) / sum_m
    k_m^(gamma) (Riascos, Mateos 2014, Eq. 7).  Exact."""
    k = fractional_degree(graph, gamma)
    return np.asarray(k / k.sum(), np.float64)


def fractional_ring_transition(distance: Any, gamma: float) -> Floats:
    """Transition probability of the fractional random walk on an infinitely
    long ring to a node at ``distance`` >= 1:
    -Gamma(gamma + 1) Gamma(d - gamma) / (Gamma(-gamma) Gamma(d + gamma + 1))
    (Riascos, Mateos 2014, Eq. 16), for 0 < gamma < 1.  It decays as
    d^-(1 + 2 gamma) (their Eq. 17)."""
    from scipy.special import gammaln, rgamma

    d = np.asarray(distance, np.float64)
    return np.asarray(-np.exp(math.lgamma(gamma + 1.0) + gammaln(d - gamma) - gammaln(d + gamma + 1.0))
                      * rgamma(-gamma), np.float64)


def _walk_laplacian_eigenvalues(graph: StaticGraph, gamma: float) -> Floats:
    """Eigenvalues of the modified fractional Laplacian I - W^(gamma), which is
    similar to the symmetric matrix K^-1/2 L^gamma K^-1/2 (K the diagonal of
    L^gamma)."""
    from .engines.walk_weights import fractional_laplacian

    lg = fractional_laplacian(graph, gamma)
    s = 1.0 / np.sqrt(np.diag(lg))
    return np.asarray(np.linalg.eigvalsh(lg * s[:, None] * s[None, :]), np.float64)


def fractional_return_probability(graph: StaticGraph, gamma: float, times: Any) -> Floats:
    """Average probability that the continuous-time fractional random walk is
    back on its start node at time t: (1/N) sum_i exp(-zeta_i t), with zeta_i
    the eigenvalues of the modified fractional Laplacian I - W^(gamma)
    (Riascos, Mateos 2014, Eq. 19).  Exact for the walk of their Eq. 18."""
    zeta = np.maximum(_walk_laplacian_eigenvalues(graph, gamma), 0.0)
    t = np.atleast_1d(np.asarray(times, np.float64))
    return np.asarray(np.exp(-np.outer(t, zeta)).mean(axis=1), np.float64)


def fractional_global_time(graph: StaticGraph, gamma: float) -> float:
    """The global time (1/N) sum_(j >= 2) 1 / zeta_j of the fractional random
    walk (Riascos, Mateos 2014, Eq. 23); N times it is Kemeny's constant of the
    discrete-time walk with the transition matrix of their Eq. 6."""
    zeta = np.sort(_walk_laplacian_eigenvalues(graph, gamma))
    return float(np.sum(1.0 / zeta[1:]) / graph.n_nodes)


# ------------------------------------------------------- self-avoiding walks
def saw_connective_constant(graph: StaticGraph) -> float:
    """<k^2> / <k> - 1: the factor by which the number of self-avoiding walks
    grows per step on a large uncorrelated random network (Herrero 2005,
    Eq. 6).  Exact on a tree-like network, i.e. for walks much shorter than the
    loops."""
    k = graph.out_degree.astype(np.float64)
    return float((k * k).mean() / k.mean() - 1.0)


def saw_loop_parameter(graph: StaticGraph) -> float:
    """w = (<k^2> - 2 <k>) / <k>^2 (Herrero 2005, Eq. 13): after n steps on an
    uncorrelated random network of N nodes a non-reversal step lands on a
    visited node with probability about w n / N (their Eq. 12)."""
    k = graph.out_degree.astype(np.float64)
    return float(((k * k).mean() - 2.0 * k.mean()) / k.mean() ** 2)


def self_intersection_survival(graph: StaticGraph, steps: Any) -> Floats:
    """Share of non-reversal walks that have not met themselves after n steps,
    exp(-w n^2 / 2N) (Herrero 2005, Eq. 15).  An approximation for uncorrelated
    random networks and n much smaller than N."""
    n = np.asarray(steps, np.float64)
    return np.asarray(np.exp(-saw_loop_parameter(graph) * n * n / (2.0 * graph.n_nodes)), np.float64)


def self_intersection_length_mean(graph: StaticGraph) -> float:
    """Mean number of steps of a non-reversal walk before it meets itself,
    sqrt(pi N / 2w) (Herrero 2005, Eq. 17).  Same approximation as
    :func:`self_intersection_survival`."""
    return math.sqrt(math.pi * graph.n_nodes / (2.0 * saw_loop_parameter(graph)))


def attrition_length_scale(graph: StaticGraph) -> tuple[int, float]:
    """The smallest degree k0 of the network and the length x0 of Herrero 2005,
    Eqs. 20-21: x0^k0 = k0 N^(k0 - 1) / Y with Y = (N_k0 / N)(k0 / <k>) w^(k0 - 1),
    N_k0 being the number of nodes of degree k0.  A kinetic growth walk
    survives n steps with probability about exp(-(n / x0)^k0)."""
    k = graph.out_degree.astype(np.float64)
    k0 = int(k.min())
    if k0 < 1:
        raise ValueError("the network has nodes without links")
    n = graph.n_nodes
    y = (np.count_nonzero(k == k0) / n) * (k0 / k.mean()) * saw_loop_parameter(graph) ** (k0 - 1)
    if y <= 0:
        raise ValueError("the formula needs <k^2> > 2 <k>")
    return k0, float((k0 * float(n) ** (k0 - 1) / y) ** (1.0 / k0))


def attrition_length_mean(graph: StaticGraph) -> float:
    """Mean number of steps of a kinetic growth walk before it is blocked,
    (x0 / k0) Gamma(1 / k0) (Herrero 2005, Eq. 23).  An approximation for
    uncorrelated random networks; it assumes walks much shorter than N and
    counts only blocking at nodes of the smallest degree."""
    k0, x0 = attrition_length_scale(graph)
    return x0 / k0 * math.gamma(1.0 / k0)
