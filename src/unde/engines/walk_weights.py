"""Derived edge weights for linear rules (``LinearRule.reweight``).

Some walks are an ordinary random walk, T = D^-1 A, on a graph whose weights
are computed from the structure of the original graph:

* the maximal entropy random walk (Burda, Duda, Luck, Waclaw 2009, Eq. 7),
  T_ij = A_ij psi_j / (lambda psi_i), is the walk on weights psi_i psi_j;
* the Levy random walk (Riascos, Mateos 2012, Eq. 2),
  T_ij = d_ij^-a / sum_l d_il^-a, is the walk on the complete graph with
  weights d_ij^-a;
* the fractional random walk (Riascos, Mateos 2014, Eq. 6),
  T_ij = -(L^g)_ij / (L^g)_ii, is the walk on the complete graph with weights
  -(L^g)_ij, L^g being a power 0 < g < 1 of the Laplacian matrix.

Nothing here is specific to one model: the functions return a
:class:`~unde.substrates.static.StaticGraph` that the E3 engine uses in place
of the original.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from ..substrates.static import StaticGraph

#: up to this size the leading eigenvector is taken from a dense decomposition
DENSE_EIGEN_NODES = 1500
#: relative agreement required of the two-sided bounds on the leading eigenvalue
_EIGEN_TOL = 1e-10
#: refinement steps allowed for the leading eigenvector
_EIGEN_ITERATIONS = 200_000
#: the distance-power graph stores every pair of nodes; refuse beyond this size
MAX_PAIR_NODES = 5000


def require_simple(graph: StaticGraph, what: str) -> None:
    """Raise unless ``graph`` is undirected and unweighted."""
    if graph.directed:
        raise ValueError(f"{what} is defined for undirected networks")
    if graph.weights is not None:
        raise ValueError(f"{what} is defined for unweighted networks")


def leading_eigenvector(graph: StaticGraph) -> tuple[float, NDArray[np.float64]]:
    """The largest eigenvalue of the adjacency matrix of a connected undirected
    graph and its eigenvector, normalised to unit sum of squares and positive
    (Perron-Frobenius).

    A standard eigensolver bounds the absolute error of the vector, which leaves
    entries many orders of magnitude below the largest one (a localised
    eigenvector) without a correct digit or sign.  The solver's vector is
    therefore only a starting point: it is made positive and refined by
    repeated multiplication with A + I, which involves no cancellation, until
    the Collatz-Wielandt bounds min_i (A x)_i / x_i <= lambda <= max_i (A x)_i / x_i
    agree to a relative ``_EIGEN_TOL``.  That certifies every entry.  Raises if
    the graph is not connected or the bounds do not meet.
    """
    if graph.directed:
        raise ValueError("the leading eigenvector is used here for undirected networks only")
    n = graph.n_nodes
    a = graph.to_scipy()
    if n < 2 or csgraph.connected_components(a, directed=False)[0] != 1:
        raise ValueError("the network must be connected (and have at least two nodes)")
    if n <= DENSE_EIGEN_NODES:
        x = np.linalg.eigh(a.toarray())[1][:, -1]
    else:
        x = spla.eigsh(a, k=1, which="LA", v0=np.ones(n) / np.sqrt(n), tol=0)[1][:, 0]
    x = np.maximum(np.abs(x), np.finfo(np.float64).tiny)
    for _ in range(_EIGEN_ITERATIONS):
        ax = a @ x
        ratio = ax / x
        low, high = float(ratio.min()), float(ratio.max())
        if high - low <= _EIGEN_TOL * high:
            x = x / np.sqrt((x * x).sum())
            return 0.5 * (low + high), np.asarray(x, np.float64)
        x = ax + x
        x /= x.max()
    raise ValueError("the leading eigenvector could not be resolved on every node: the largest "
                     "eigenvalue is too close to the next one")


def eigenvector_weighted(graph: StaticGraph) -> StaticGraph:
    """The same edges with weight psi_i psi_j on edge i-j."""
    _, psi = leading_eigenvector(graph)
    rows = np.repeat(np.arange(graph.n_nodes), np.diff(graph.indptr))
    w = psi[rows] * psi[graph.indices]
    return StaticGraph(graph.n_nodes, graph.indptr, graph.indices, w,
                       graph.indptr, graph.indices, w, False, None)


def distances(graph: StaticGraph) -> NDArray[np.float64]:
    """Matrix of shortest-path lengths (number of links) of a connected
    undirected graph."""
    if graph.directed:
        raise ValueError("shortest-path distances are used here for undirected networks only")
    d = np.asarray(csgraph.shortest_path(graph.to_scipy(), method="D", directed=False,
                                         unweighted=True), np.float64)
    if graph.n_nodes < 2 or not np.all(np.isfinite(d)):
        raise ValueError("the network must be connected (and have at least two nodes)")
    return d


def distance_power_weighted(graph: StaticGraph, exponent: float) -> StaticGraph:
    """The complete graph on the same nodes with weight d_ij^-exponent on the
    pair i, j."""
    n = graph.n_nodes
    if n > MAX_PAIR_NODES:
        raise ValueError(f"this rule stores a weight for every pair of nodes and is limited to "
                         f"{MAX_PAIR_NODES} nodes; the network has {n}")
    if exponent < 0:
        raise ValueError("the distance exponent must not be negative")
    d = distances(graph)
    off = ~np.eye(n, dtype=bool)
    w = np.power(d[off], -float(exponent))
    indices = np.broadcast_to(np.arange(n, dtype=np.int32), (n, n))[off]
    indptr = np.arange(n + 1, dtype=np.int64) * (n - 1)
    return StaticGraph(n, indptr, indices, w, indptr, indices, w, False, None)


def fractional_laplacian(graph: StaticGraph, exponent: float) -> NDArray[np.float64]:
    """The matrix L^exponent of a connected, undirected, unweighted graph, with
    L = D - A its Laplacian matrix (dense, N x N).

    Built from the eigenvalues mu_m and orthonormal eigenvectors Psi_m of L as
    sum_m mu_m^exponent Psi_m Psi_m^T (Riascos, Mateos 2014, Eq. 4).  The
    eigenvalue 0 of the constant vector is left out, as in that sum, so every
    row adds up to zero to rounding.  Costs O(N^3).
    """
    require_simple(graph, "the fractional Laplacian")
    n = graph.n_nodes
    if n > MAX_PAIR_NODES:
        raise ValueError(f"this rule stores a weight for every pair of nodes and is limited to "
                         f"{MAX_PAIR_NODES} nodes; the network has {n}")
    if not 0.0 < exponent <= 1.0:
        raise ValueError("the exponent of the fractional Laplacian must be above 0 and at most 1")
    a = graph.to_scipy()
    if n < 2 or csgraph.connected_components(a, directed=False)[0] != 1:
        raise ValueError("the network must be connected (and have at least two nodes)")
    lap = np.diag(np.asarray(a.sum(axis=1), np.float64).ravel()) - a.toarray()
    mu, psi = np.linalg.eigh(lap)
    # the smallest eigenvalue is 0 (constant vector) and is the only zero of a connected graph
    powers = np.power(np.maximum(mu[1:], 0.0), float(exponent))
    return np.asarray((psi[:, 1:] * powers) @ psi[:, 1:].T, np.float64)


def fractional_laplacian_weighted(graph: StaticGraph, exponent: float) -> StaticGraph:
    """The complete graph on the same nodes with weight -(L^exponent)_ij on the
    pair i, j.

    Its Laplacian matrix is L^exponent and its random walk has
    T_ij = -(L^exponent)_ij / (L^exponent)_ii.  For 0 < exponent < 1 and a
    connected graph every off-diagonal entry of L^exponent is negative
    (L^g is a positive multiple of the integral over t of (I - exp(-tL)) t^(-1-g),
    and exp(-tL) is positive), so all weights are positive; values that rounding
    makes negative are set to 0.  With exponent 1 the graph itself is returned.
    """
    if exponent == 1.0:
        require_simple(graph, "the fractional Laplacian")
        distances(graph)  # raises unless connected
        return graph
    lg = fractional_laplacian(graph, exponent)
    n = graph.n_nodes
    off = ~np.eye(n, dtype=bool)
    w = np.maximum(-lg[off], 0.0)
    indices = np.broadcast_to(np.arange(n, dtype=np.int32), (n, n))[off]
    indptr = np.arange(n + 1, dtype=np.int64) * (n - 1)
    return StaticGraph(n, indptr, indices, w, indptr, indices, w, False, None)


def reweighted(graph: StaticGraph, kind: str, value: float | None = None) -> StaticGraph:
    """The derived graph for ``LinearRule.reweight`` = ``kind``."""
    if kind == "none":
        return graph
    if kind == "leading-eigenvector":
        return eigenvector_weighted(graph)
    if kind == "distance-power":
        if value is None:
            raise ValueError("distance-power weights need an exponent")
        return distance_power_weighted(graph, value)
    if kind == "fractional-laplacian":
        if value is None:
            raise ValueError("fractional-Laplacian weights need an exponent")
        return fractional_laplacian_weighted(graph, value)
    raise KeyError(f"unknown reweighting {kind!r}")
