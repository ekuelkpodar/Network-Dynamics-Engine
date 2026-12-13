"""Closed-form results for three walk models: the continuous-time quantum
walk (PM-148), the non-backtracking random walk (PM-167) and the rotor walk
(PM-321).  The functions are re-exported by :mod:`unde.analytic`.

Each function states the assumption under which its result holds.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .substrates.static import StaticGraph

Floats = NDArray[np.float64]

__all__ = [
    "ctqw_average_return", "ctqw_complete_graph_probability", "ctqw_long_time_average",
    "ctqw_long_time_return", "ctqw_ring_amplitude", "ctqw_star_return_probability",
    "ctqw_transition_probabilities", "ctrw_transition_probabilities",
    "nonbacktracking_mixing_rate", "nonbacktracking_transition_matrix",
    "nonbacktracking_walk_counts", "regular_graph_spectrum", "rotor_circuit_length",
    "rotor_expected_rotations", "rotor_mean_moves", "rotor_recurrent_count",
    "rotor_toppling_matrix", "simple_walk_mixing_rate",
]


# ------------------------------------------- continuous-time quantum walk
def _laplacian_modes(graph: StaticGraph) -> tuple[Floats, Floats]:
    """Eigenvalues and orthonormal eigenvectors (columns) of the connectivity
    matrix A = D - (adjacency) of an undirected, unweighted graph."""
    if graph.directed or graph.weights is not None:
        raise ValueError("defined for undirected networks without link weights")
    adj = np.asarray(graph.to_scipy().todense(), np.float64)
    values, vectors = np.linalg.eigh(np.diag(adj.sum(axis=1)) - adj)
    return np.asarray(values, np.float64), np.asarray(vectors, np.float64)


def ctqw_transition_probabilities(graph: StaticGraph, t: float, gamma: float = 1.0) -> Floats:
    """pi[k, j](t) = |<k| exp(-i H t) |j>|^2 with H = gamma A, the probability
    to find at node k a quantum walk started on node j (Mülken, Blumen 2011,
    Sec. 2.3, their Eq. for pi_{k,j}(t) in terms of eigenvalues and
    eigenstates).  Exact; uses a full eigendecomposition, O(N^3)."""
    values, vectors = _laplacian_modes(graph)
    amplitude = (vectors * np.exp(-1j * gamma * t * values)) @ vectors.T
    return np.asarray(np.abs(amplitude) ** 2, np.float64)


def ctrw_transition_probabilities(graph: StaticGraph, t: float, gamma: float = 1.0) -> Floats:
    """p[k, j](t) = <k| exp(-gamma A t) |j>, the classical continuous-time
    random walk with rate gamma on every link (Mülken, Blumen 2011, Sec. 2.2).
    Exact; tends to 1/N on a connected network."""
    values, vectors = _laplacian_modes(graph)
    return np.asarray((vectors * np.exp(-gamma * t * values)) @ vectors.T, np.float64)


def _levels(values: Floats) -> list[NDArray[np.int64]]:
    """Indices of the eigenvalues, grouped into degenerate levels."""
    order = np.argsort(values)
    tol = 1e-8 * max(1.0, float(np.abs(values).max()))
    groups: list[list[int]] = [[int(order[0])]]
    for a, b in pairwise(order):
        if values[b] - values[a] <= tol:
            groups[-1].append(int(b))
        else:
            groups.append([int(b)])
    return [np.asarray(g, np.int64) for g in groups]


def ctqw_long_time_average(graph: StaticGraph) -> Floats:
    """chi[k, j]: the long-time average of pi[k, j](t) (Mülken, Blumen 2011,
    Sec. 2.3): the sum over pairs of eigenstates of equal energy of
    <k|n><n|j><j|m><m|k>.  Exact, up to the tolerance (1e-8 of the largest
    eigenvalue) within which two eigenvalues count as equal.  Independent of
    gamma."""
    values, vectors = _laplacian_modes(graph)
    chi = np.zeros((values.size, values.size))
    for level in _levels(values):
        projector = vectors[:, level] @ vectors[:, level].T
        chi += projector ** 2
    return chi


def ctqw_average_return(graph: StaticGraph, t: float, gamma: float = 1.0) -> tuple[float, float, float]:
    """Average return probabilities at time t (Mülken, Blumen 2011, Sec. 3):
    the quantum one (1/N) sum_j pi[j, j](t), its lower bound
    |(1/N) sum_n exp(-i E_n t)|^2, which needs the eigenvalues only, and the
    classical one (1/N) sum_n exp(-E_n t).  Exact."""
    values, vectors = _laplacian_modes(graph)
    amplitude = ((vectors ** 2) * np.exp(-1j * gamma * t * values)).sum(axis=1)
    quantum = float(np.mean(np.abs(amplitude) ** 2))
    bound = float(np.abs(np.mean(np.exp(-1j * gamma * t * values))) ** 2)
    classical = float(np.mean(np.exp(-gamma * t * values)))
    return quantum, bound, classical


def ctqw_long_time_return(graph: StaticGraph) -> tuple[float, float]:
    """Long-time average of the average return probability, (1/N) sum_j
    chi[j, j], and its lower bound (1/N^2) sum over pairs of equal eigenvalues
    (Mülken, Blumen 2011, Sec. 3).  Exact, with the tolerance of
    :func:`ctqw_long_time_average`."""
    values, _ = _laplacian_modes(graph)
    n = values.size
    bound = sum(int(level.size) ** 2 for level in _levels(values)) / n ** 2
    return float(np.trace(ctqw_long_time_average(graph)) / n), float(bound)


def ctqw_ring_amplitude(n: int, distance: int, t: float) -> complex:
    """Transition amplitude of the quantum walk between two nodes ``distance``
    links apart on a ring of n nodes, with gamma = 1 (Mülken, Blumen 2011,
    Sec. 2.4): exp(-2it) / N * sum_m exp(2it cos(2 pi m / N)) exp(-2 pi i m d / N).
    Exact."""
    m = np.arange(1, n + 1)
    total = np.sum(np.exp(2j * t * np.cos(2 * np.pi * m / n)) * np.exp(-2j * np.pi * m * distance / n))
    return complex(np.exp(-2j * t) * total / n)


def ctqw_star_return_probability(n: int, t: float, core: bool = True) -> float:
    """Probability that a quantum walk on a star of n nodes (one core, n - 1
    leaves), gamma = 1, is back on its start node at time t (Mülken, Blumen
    2011, Sec. 4.1.2): started on the core, or on a leaf.  Exact."""
    if core:
        return (n * n - 2 * n + 2) / n ** 2 + 2 * (n - 1) / n ** 2 * math.cos(n * t)
    return ((n ** 4 - 4 * n ** 3 + 5 * n ** 2 - 2 * n + 2)
            + (2 * n ** 3 - 6 * n ** 2 + 4 * n) * math.cos(t)
            + (2 * n ** 2 - 4 * n) * math.cos((n - 1) * t)
            + (2 * n - 2) * math.cos(n * t)) / (n ** 2 * (n - 1) ** 2)


def ctqw_complete_graph_probability(n: int, t: float, same: bool = True) -> float:
    """Transition probability of the quantum walk on the complete graph of n
    nodes, gamma = 1: to the start node (``same``) or to any one other node
    (Mülken, Blumen 2011, Sec. 4.1.3).  Exact."""
    if same:
        return (n * n - 2 * n + 2) / n ** 2 + 2 * (n - 1) / n ** 2 * math.cos(n * t)
    return 2 / n ** 2 - 2 / n ** 2 * math.cos(n * t)


# ------------------------------------------ non-backtracking random walk
def regular_graph_spectrum(graph: StaticGraph) -> tuple[int, float]:
    """(d, lambda) of a d-regular undirected graph: its degree and the largest
    absolute value of an eigenvalue of its adjacency matrix other than the
    first one, d (Alon, Benjamini, Lubetzky, Sodin 2007, Sec. 1.1).  lambda < d
    exactly when the graph is connected and not bipartite."""
    if graph.directed or graph.weights is not None:
        raise ValueError("defined for undirected networks without link weights")
    deg = np.asarray(graph.out_degree)
    if deg.size == 0 or np.any(deg != deg[0]):
        raise ValueError("the network is not regular: all nodes must have the same number of links")
    values = np.sort(np.linalg.eigvalsh(np.asarray(graph.to_scipy().todense(), np.float64)))
    return int(deg[0]), float(max(abs(values[0]), abs(values[-2])))


def nonbacktracking_walk_counts(graph: StaticGraph, k: int) -> Floats:
    """A^(k): entry (u, v) is the number of non-backtracking walks of k >= 1
    steps from u to v on a d-regular graph, from the recurrence A^(1) = A,
    A^(2) = A^2 - d I, A^(k+1) = A A^(k) - (d - 1) A^(k-1) (Alon, Benjamini,
    Lubetzky, Sodin 2007, Eq. 10).  Exact (in floating point: counts above
    2^53 are rounded)."""
    d, _ = regular_graph_spectrum(graph)
    if k < 1:
        raise ValueError("k must be at least 1")
    a = np.asarray(graph.to_scipy().todense(), np.float64)
    before, now = a, a @ a - d * np.eye(a.shape[0])
    if k == 1:
        return a
    for _ in range(k - 2):
        before, now = now, a @ now - (d - 1) * before
    return now


def nonbacktracking_transition_matrix(graph: StaticGraph, k: int) -> Floats:
    """P~^(k) = A^(k) / (d (d - 1)^(k-1)): entry (u, v) is the probability that
    a non-backtracking random walk started at u is at v after k steps on a
    d-regular graph (Alon, Benjamini, Lubetzky, Sodin 2007, Eq. 13).  Exact."""
    d, _ = regular_graph_spectrum(graph)
    if k < 1:
        raise ValueError("k must be at least 1")
    # the recurrence of the counts divided through by the normalisation, so
    # that nothing overflows: P(k+1) = (A P(k) - P(k-1)) / (d - 1) for k >= 2
    a = np.asarray(graph.to_scipy().todense(), np.float64)
    before = a / d
    if k == 1:
        return before
    now = (a @ a - d * np.eye(a.shape[0])) / (d * (d - 1))
    for _ in range(k - 2):
        before, now = now, (a @ now - before) / (d - 1)
    return now


def nonbacktracking_mixing_rate(d: int, lam: float) -> float:
    """Mixing rate of the non-backtracking random walk on a d-regular graph
    (d >= 3) whose second largest eigenvalue in absolute value is lam < d:
    psi(lam / (2 sqrt(d - 1))) / sqrt(d - 1), with psi(x) = x + sqrt(x^2 - 1)
    for x >= 1 and 1 otherwise (Alon, Benjamini, Lubetzky, Sodin 2007,
    Theorem 1.1, Eq. 6).  The largest deviation of a k-step probability from 1/n
    decays like this rate to the power k.  Exact."""
    if d < 3 or not 0 <= lam < d:
        raise ValueError("needs d >= 3 and 0 <= lambda < d")
    x = lam / (2 * math.sqrt(d - 1))
    psi = x + math.sqrt(x * x - 1) if x >= 1 else 1.0
    return psi / math.sqrt(d - 1)


def simple_walk_mixing_rate(d: int, lam: float) -> float:
    """Mixing rate of the simple random walk on a d-regular graph whose second
    largest eigenvalue in absolute value is lam: lam / d (Alon, Benjamini,
    Lubetzky, Sodin 2007, Sec. 1.2).  Exact."""
    return lam / d


# ---------------------------------------------------------------- rotor walk
def rotor_circuit_length(graph: StaticGraph) -> int:
    """Length of the Euler circuit a rotor walk ends in on a closed graph: the
    number of link directions, sum_j tau_j (Priezzhev, Dhar, Dhar,
    Krishnamurthy 1996).  Exact, for a connected graph in which every node has
    as many incoming as outgoing links."""
    return int(np.asarray(graph.out_degree).sum())


def rotor_toppling_matrix(graph: StaticGraph, sink: Any) -> tuple[Floats, NDArray[np.int64]]:
    """The matrix Delta of an open graph and the numbers of the nodes it is
    indexed by (all nodes but the sinks): Delta[i, i] is the number of links
    leaving i and -Delta[i, j] the number of links from i to j (Priezzhev,
    Dhar, Dhar, Krishnamurthy 1996, above their Eq. 3)."""
    n = int(graph.n_nodes)
    is_sink = np.zeros(n, np.bool_)
    is_sink[np.asarray(sink, np.int64).ravel()] = True
    keep = np.flatnonzero(~is_sink).astype(np.int64)
    adj = np.asarray(graph.to_scipy().todense(), np.float64)
    adj = (adj != 0).astype(np.float64)
    delta = np.diag(adj.sum(axis=1)) - adj
    return delta[np.ix_(keep, keep)], keep


def rotor_recurrent_count(graph: StaticGraph, sink: Any) -> int:
    """Number of recurrent arrow configurations of the open rotor walk,
    det(Delta): the number of spanning trees directed to the sink (Priezzhev,
    Dhar, Dhar, Krishnamurthy 1996).  In the steady state they are equally
    likely.  Exact, rounded from a floating-point determinant."""
    delta, _ = rotor_toppling_matrix(graph, sink)
    return round(float(np.linalg.det(delta)))


def rotor_expected_rotations(graph: StaticGraph, sink: Any) -> Floats:
    """G = Delta^-1: G[i, j] is the expected number of full turns of the arrow
    at j while a walker added at i walks to the sink, in the steady state
    (Priezzhev, Dhar, Dhar, Krishnamurthy 1996, Eq. 4).  Rows and columns are
    the nodes that are not sinks, in increasing order.  Exact."""
    delta, _ = rotor_toppling_matrix(graph, sink)
    return np.asarray(np.linalg.inv(delta), np.float64)


def rotor_mean_moves(graph: StaticGraph, sink: Any) -> Floats:
    """Expected number of moves a walker added at each non-sink node makes
    before it leaves, in the steady state: sum_j G[i, j] Delta[j, j]
    (Priezzhev, Dhar, Dhar, Krishnamurthy 1996, text at Eq. 4: the expected
    number of steps leaving j is G[i, j] Delta[j, j]).  Exact."""
    delta, _ = rotor_toppling_matrix(graph, sink)
    return np.asarray(np.linalg.inv(delta) @ np.diag(delta), np.float64)
