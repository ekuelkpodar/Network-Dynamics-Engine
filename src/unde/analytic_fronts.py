"""Closed-form results for the reinforced random walk (PM-322), the wave
equations on a graph (PM-041) and the arrival time of a front (PM-043).  The
functions are re-exported by :mod:`unde.analytic`.

Each function states the assumption under which its result holds.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .substrates.static import StaticGraph

Floats = NDArray[np.float64]

__all__ = [
    "edge_wave_frequencies", "edge_wave_solution", "eikonal_flat_front_time",
    "eikonal_upwind_residual", "polya_urn_draws_pmf", "reinforced_walk_path_probability",
    "reinforced_walk_tree_urn", "vertex_wave_solution",
]


# ------------------------------------------------ reinforced random walk
def reinforced_walk_path_probability(graph: StaticGraph, path: Sequence[int], increment: float = 1.0,
                                     once: bool = False) -> float:
    """Probability that the edge-reinforced walk started on ``path[0]`` takes
    exactly the steps of ``path`` (Pemantle 2007, Sec. 5: every link starts
    with weight 1, or its own weight on a weighted network; a step goes to a
    neighbour with probability proportional to the weight of the link; the
    weight of the link crossed then grows by ``increment``, with ``once`` only
    at its first crossing).  Exact.  By the source's Theorem 5.1 the result
    for ``once=False`` depends only on the start and on how often every link
    is crossed in each direction."""
    if graph.directed:
        raise ValueError("defined for undirected networks")
    weight: dict[tuple[int, int], float] = {}
    for u in range(graph.n_nodes):
        for j in range(int(graph.indptr[u]), int(graph.indptr[u + 1])):
            v = int(graph.indices[j])
            weight[min(u, v), max(u, v)] = 1.0 if graph.weights is None else float(graph.weights[j])
    crossed: set[tuple[int, int]] = set()
    prob = 1.0
    for u, v in pairwise(int(x) for x in path):
        key = (min(u, v), max(u, v))
        if key not in weight:
            raise ValueError(f"nodes {u} and {v} are not linked")
        near = graph.indices[graph.indptr[u]:graph.indptr[u + 1]]
        total = sum(weight[min(u, int(z)), max(u, int(z))] for z in near)
        prob *= weight[key] / total
        if not once or key not in crossed:
            weight[key] += increment
        crossed.add(key)
    return prob


def reinforced_walk_tree_urn(degree: int, increment: float = 1.0, start: bool = False) -> Floats:
    """Parameters of the Dirichlet distribution of the long-run shares of the
    departures from a node of a tree that go along each of its ``degree``
    links, for the edge-reinforced walk with the given increment c (Pemantle
    2007, Sec. 5.1).  The departures from a node form a Pólya urn that starts
    with one ball per link and gains 2c balls per draw (a link left by is
    crossed again on the way back); at a node other than the start the link
    towards the start, listed first, has 1 + c balls, because the walk arrived
    by it.  The parameters are the initial numbers divided by 2c:
    ((1 + c) / 2c, 1 / 2c, ..., 1 / 2c), or all 1 / 2c at the start node.
    Holds on a tree (on a graph with cycles the urns interact)."""
    if degree < 1 or increment <= 0:
        raise ValueError("needs at least one link and a positive increment")
    alpha = np.full(degree, 1.0 / (2.0 * increment))
    if not start:
        alpha[0] = (1.0 + increment) / (2.0 * increment)
    return alpha


def polya_urn_draws_pmf(draws: int, alpha: float, beta: float) -> Floats:
    """Distribution of the number k of balls of the first colour among the
    first ``draws`` draws from a two-colour Pólya urn whose limiting share of
    that colour is Beta(alpha, beta): the beta-binomial distribution
    C(m, k) B(k + alpha, m - k + beta) / B(alpha, beta), k = 0..m.  Exact for
    every m; it follows from the exchangeability of the draws (Pemantle 2007,
    Lemma 2.5 and Eq. 2.5, with initial numbers alpha and beta in units of the
    reinforcement)."""
    if draws < 0 or alpha <= 0 or beta <= 0:
        raise ValueError("needs draws >= 0 and positive alpha and beta")
    k = np.arange(draws + 1)
    log_p = np.array([
        math.lgamma(draws + 1) - math.lgamma(i + 1) - math.lgamma(draws - i + 1)
        + math.lgamma(i + alpha) + math.lgamma(draws - i + beta) - math.lgamma(draws + alpha + beta)
        - math.lgamma(alpha) - math.lgamma(beta) + math.lgamma(alpha + beta) for i in k])
    return np.asarray(np.exp(log_p), np.float64)


# ------------------------------------------------ wave equations on a graph
def _weighted_adjacency(graph: StaticGraph) -> Floats:
    if graph.directed:
        raise ValueError("defined for undirected networks")
    return np.asarray(graph.to_scipy().todense(), np.float64)


def vertex_wave_solution(graph: StaticGraph, u0: Any, t: float, c: float = 1.0) -> Floats:
    """u(t) = cos(c t sqrt(Delta_V)) u0, the solution of the vertex-based wave
    equation d2u/dt2 = -c^2 Delta_V u started at rest from ``u0`` (Friedman,
    Tillich 2004, Sec. 4), with (Delta_V u)(v) = sum_e a_e (u_v - u_w) their
    Eq. (2.5) for unit lengths and the counting measure on the nodes.  Exact;
    uses a full eigendecomposition, O(N^3)."""
    adj = _weighted_adjacency(graph)
    values, vectors = np.linalg.eigh(np.diag(adj.sum(axis=1)) - adj)
    omega = np.sqrt(np.clip(values, 0.0, None))
    return np.asarray(vectors @ (np.cos(c * t * omega) * (vectors.T @ np.asarray(u0, np.float64))), np.float64)


def _normalised_modes(graph: StaticGraph) -> tuple[Floats, Floats, Floats]:
    """Eigenvalues of the row-normalised adjacency matrix A~ = D^-1 A, the
    orthonormal eigenvectors of the symmetric D^-1/2 A D^-1/2 and the row sums."""
    adj = _weighted_adjacency(graph)
    strength = adj.sum(axis=1)
    if np.any(strength <= 0):
        raise ValueError("every node needs at least one link")
    root = np.sqrt(strength)
    values, vectors = np.linalg.eigh(adj / np.outer(root, root))
    return np.clip(values, -1.0, 1.0), vectors, root


def edge_wave_solution(graph: StaticGraph, u0: Any, k: int) -> Floats:
    """Displacements of the nodes after k time units in the edge-based wave
    equation with unit lengths and unit speed, started at rest from ``u0``:
    T_k(A~) u0 (Friedman, Tillich 2004, Theorem 4.9), computed as
    cos(k arccos(lambda)) on the eigenvalues lambda of A~.  Exact; O(N^3)."""
    values, vectors, root = _normalised_modes(graph)
    coefficients = vectors.T @ (root * np.asarray(u0, np.float64))
    return np.asarray((vectors @ (np.cos(k * np.arccos(values)) * coefficients)) / root, np.float64)


def edge_wave_frequencies(graph: StaticGraph) -> Floats:
    """The angles arccos(lambda) in [0, pi] of the eigenvalues lambda of the
    normalised adjacency matrix, in increasing order.  By Theorem 3.5 of
    Friedman and Tillich (2004) the frequencies omega of the edge-based
    Laplacian (eigenvalues omega^2) on a connected graph with unit lengths are
    these angles and 2 pi minus them, each plus every multiple of 2 pi,
    together with the multiples of pi with multiplicity |E| - |V|."""
    values, _vectors, _root = _normalised_modes(graph)
    return np.asarray(np.sort(np.arccos(values)), np.float64)


# ------------------------------------------------ arrival time of a front
def eikonal_flat_front_time(row: int, spacing: float = 1.0, speed: float = 1.0) -> float:
    """Arrival time at row number ``row`` (the front starts on row 0) of a flat
    front moving with the same speed everywhere: row * spacing / speed.  Exact
    for the Eikonal equation and for its upwind difference form (Sethian 1996,
    Eqs. 6 and 8), which in this case has only one non-zero difference."""
    return row * spacing / speed


def eikonal_upwind_residual(shape: Sequence[int], times: Any, speed: Any, spacing: float = 1.0,
                            periodic: bool = True) -> Floats:
    """Left side minus right side of the upwind difference equation of
    Sethian (1996, Eqs. 8 and 9), in the dimensionless form

        sum over the axes of max(T - T_a, T - T_b, 0)^2 * (F / h)^2 - 1,

    at every point of a lattice with the given side lengths (first coordinate
    fastest, the numbering of ``unde.substrates.lattice``).  A neighbour beyond
    an open side is left out.  Zero wherever ``times`` solves the equation;
    the points of the initial front (T = 0) are not covered by the equation
    and get the value -1."""
    sides = tuple(int(s) for s in shape)
    grid = np.asarray(times, np.float64).reshape(sides[::-1])
    total = np.zeros_like(grid)
    for axis in range(grid.ndim):
        if periodic:
            down, up = np.roll(grid, 1, axis), np.roll(grid, -1, axis)
        else:
            pad = np.full_like(np.take(grid, [0], axis), np.inf)
            down = np.concatenate([pad, np.delete(grid, -1, axis)], axis)
            up = np.concatenate([np.delete(grid, 0, axis), pad], axis)
        total += np.maximum(grid - np.minimum(down, up), 0.0) ** 2
    f = np.broadcast_to(np.asarray(speed, np.float64).ravel(), (grid.size,)).reshape(grid.shape)
    return np.asarray(total * (f / spacing) ** 2 - 1.0, np.float64).ravel()
