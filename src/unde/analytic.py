"""Closed-form and semi-analytic predictions used for checks and comparisons.

Each function states the assumption under which its result holds.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray
from scipy.special import gammaincc
from scipy.stats import poisson

from .substrates import metrics
from .substrates.static import StaticGraph


# ------------------------------------------------------------- epidemics
def sis_threshold_lower_bound(graph: StaticGraph) -> float:
    """1 / Lambda_1, with Lambda_1 the largest adjacency eigenvalue.

    For SIS this is the individual-based mean-field threshold of beta/mu and a
    rigorous lower bound on the true threshold (Pastor-Satorras et al. 2015,
    Eqs. 34 and 43).  It is not the exact threshold on sparse graphs.
    """
    return 1.0 / metrics.spectral_radius(graph)


def sir_transmissibility(beta: float, gamma: float) -> float:
    """Probability that an infected node infects a given neighbour before it is
    removed, for exponential removal: beta / (beta + gamma)
    (Pastor-Satorras et al. 2015, Eq. 61 with lambda = beta/gamma)."""
    return beta / (beta + gamma)


def sir_threshold_tree(graph: StaticGraph) -> float:
    """Critical beta/gamma on a locally tree-like, degree-uncorrelated network:
    <k> / (<k^2> - 2<k>) (Pastor-Satorras et al. 2015, Eq. 62)."""
    k1, k2 = metrics.degree_moments(graph)
    return k1 / (k2 - 2.0 * k1)


def bond_percolation_threshold(graph: StaticGraph) -> float:
    """Critical bond occupation probability on a locally tree-like,
    degree-uncorrelated network: <k> / (<k^2> - <k>)."""
    k1, k2 = metrics.degree_moments(graph)
    return k1 / (k2 - k1)


def percolation_giant_fraction(graph: StaticGraph, occupation: float) -> float:
    """Fraction of nodes in the giant bond-percolation cluster of a
    configuration-model network with this graph's degree distribution.

    Solves u = G1(1 - T + T u), S = 1 - G0(1 - T + T u) by fixed-point
    iteration (generating-function theory; assumes a locally tree-like,
    degree-uncorrelated network).  With T = beta / (beta + gamma) this is the
    final size of a large SIR outbreak; with T = p it is the size of a large
    Independent Cascade.
    """
    k, pk = metrics.degree_distribution(graph)
    kf = k.astype(np.float64)
    mean = float((kf * pk).sum())
    if mean == 0.0:
        return 0.0
    u = 0.0
    for _ in range(100_000):
        x = 1.0 - occupation + occupation * u
        new = float((kf * pk * np.power(x, np.maximum(kf - 1.0, 0.0))).sum() / mean)
        if abs(new - u) < 1e-14:
            u = new
            break
        u = new
    x = 1.0 - occupation + occupation * u
    return float(1.0 - (pk * np.power(x, kf)).sum())


def sir_final_size(graph: StaticGraph, beta: float, gamma: float) -> float:
    """Expected fraction ever infected in a large SIR outbreak (see
    :func:`percolation_giant_fraction`)."""
    return percolation_giant_fraction(graph, sir_transmissibility(beta, gamma))


def final_size_mean_field(r0: float) -> float:
    """Non-zero root of r = 1 - exp(-R0 r); zero when R0 <= 1."""
    if r0 <= 1.0:
        return 0.0
    r = 1.0
    for _ in range(100_000):
        new = 1.0 - math.exp(-r0 * r)
        if abs(new - r) < 1e-15:
            break
        r = new
    return r


def si_complete_graph_mean_time(n: int, beta: float, initial: int = 1) -> float:
    """Exact mean time for SI to infect a complete graph of ``n`` nodes:
    the sum over i of 1 / (beta i (n - i)), a pure-birth chain."""
    return sum(1.0 / (beta * i * (n - i)) for i in range(initial, n))


# ------------------------------------------------------------- cascades
def watts_cascade_condition_poisson(z: float, phi: float) -> float:
    """z * Q(K - 1, z) for a Poisson degree distribution with mean ``z`` and a
    common threshold ``phi``, with K = floor(1 / phi).  Global cascades are
    possible when this exceeds 1 (Watts 2002, condition z Q(K* - 1, z) = 1).
    """
    big_k = math.floor(1.0 / phi + 1e-12)
    if big_k < 2:
        return 0.0
    # sum_{k=2..K} k (k-1) p_k = z^2 P[Poisson(z) <= K-2] = z^2 Q(K-1, z)
    return float(z * gammaincc(big_k - 1, z))


def watts_cascade_window_poisson(phi: float, z_max: float = 60.0) -> tuple[float, float] | None:
    """Lower and upper mean degree between which global cascades are possible
    on a Poisson random graph, or ``None`` if there is no window."""
    zs = np.linspace(1e-3, z_max, 600_001)
    big_k = math.floor(1.0 / phi + 1e-12)
    if big_k < 2:
        return None
    vals = zs * poisson.cdf(big_k - 2, zs)
    inside = np.nonzero(vals > 1.0)[0]
    if inside.size == 0:
        return None
    return float(zs[inside[0]]), float(zs[inside[-1]])


# ------------------------------------------------------------- linear
def random_walk_stationary(graph: StaticGraph) -> NDArray[np.float64]:
    """Stationary density of the random walk on a connected undirected graph:
    strength / total strength (Masuda et al. 2017, Eq. 31)."""
    if graph.directed:
        raise ValueError("closed form holds for undirected graphs only")
    s = graph.out_strength
    return s / s.sum()


def restart_walk_closed_form(
    graph: StaticGraph, restart: float, start: Any, normalization: str = "random-walk"
) -> NDArray[np.float64]:
    """r = restart * (I - (1 - restart) W)^-1 e (Tong et al. 2006, Eq. 2 with c = 1 - restart)."""
    from .engines.e3_linear import build_operator

    w = build_operator(graph, {"random-walk": "T-left", "symmetric": "W-sym"}[normalization])
    e = np.asarray(start, np.float64)
    lhs = sp.eye_array(graph.n_nodes, format="csc") - (1.0 - restart) * sp.csc_array(w)
    return np.asarray(restart * spla.spsolve(lhs, e))


def friedkin_johnsen_fixed_point(
    graph: StaticGraph, alpha: float, beta: float, initial: Any
) -> NDArray[np.float64]:
    """Y_inf = (I - alpha W)^-1 beta Y_1 (Friedkin & Johnsen 1990, Eq. 6), W = D^-1 A."""
    w = metrics.transition_matrix(graph)
    lhs = sp.eye_array(graph.n_nodes, format="csc") - alpha * sp.csc_array(w)
    return np.asarray(beta * spla.spsolve(lhs, np.asarray(initial, np.float64)))


def laplacian_relaxation(graph: StaticGraph) -> dict[str, float]:
    """Algebraic connectivity lambda_2 of L = D - A for a connected undirected
    graph; under dx/dt = -D L x the slowest mode decays as exp(-D lambda_2 t)."""
    if graph.directed:
        raise ValueError("defined here for undirected graphs only")
    lap = metrics.laplacian(graph)
    if graph.n_nodes <= 400:
        vals = np.linalg.eigvalsh(lap.toarray())
    else:
        vals = np.sort(spla.eigsh(lap.astype(np.float64), k=2, sigma=-1e-6, which="LM",
                                  return_eigenvectors=False))
    return {"lambda_2": float(vals[1])}
