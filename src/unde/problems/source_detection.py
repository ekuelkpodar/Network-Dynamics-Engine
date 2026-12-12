"""Source detection: rumor centrality.

Source: Shah and Zaman, "Rumors in a network: who's the culprit?", IEEE Trans.
Inf. Theory 57, 5163 (2011) (doi:10.1109/TIT.2011.2158885); read from the
authors' preprint of the same paper, arXiv:0909.4370 (Sections 2-5 in full,
the proofs of Section 6 and the appendices not).

Setting (Sec. 2.1-2.2): a rumor started at one unknown node and spread along
the edges as in the SI model with independent, identically distributed
exponential delays.  The set of nodes that have the rumor is observed at one
moment, without times.  The estimate of the source is the "rumor center", the
node with the largest rumor centrality.

Rumor centrality R(v, G_N) of node v in a tree G_N of N infected nodes
(Definition 1) is the number of orders in which the rumor could have reached
all N nodes starting from v.  It equals N! divided by the product, over all
nodes u, of the size of the subtree below u when the tree hangs from v
(Eq. 10), and all N values follow from one upward and one downward pass over
the tree (Eq. 12, Algorithm 1).  On a regular tree every order is equally
likely, so the rumor center is the maximum-likelihood estimate (Eq. 6).  When
the infected nodes do not form a tree the paper evaluates each node on a
breadth-first tree rooted at that node (Eq. 24).

Not implemented: the degree-correcting "BFS heuristic" factor of Eqs. (7)-(8),
and dynamic message passing (the registry row's second method, a different
paper).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray
from scipy.special import gammaln

from ..engines.stepped import generator
from ..substrates.static import StaticGraph


@njit(cache=True)
def _induced(indptr, indices, nodes, local):  # type: ignore[no-untyped-def]
    """CSR adjacency of the subgraph induced on ``nodes`` (local indices)."""
    m = nodes.shape[0]
    ptr = np.zeros(m + 1, np.int64)
    for i in range(m):
        u = nodes[i]
        c = 0
        for j in range(indptr[u], indptr[u + 1]):
            if local[indices[j]] >= 0:
                c += 1
        ptr[i + 1] = ptr[i] + c
    adj = np.empty(ptr[m], np.int64)
    k = 0
    for i in range(m):
        u = nodes[i]
        for j in range(indptr[u], indptr[u + 1]):
            w = local[indices[j]]
            if w >= 0:
                adj[k] = w
                k += 1
    return ptr, adj


@njit(cache=True)
def _bfs(ptr, adj, root, order, parent):  # type: ignore[no-untyped-def]
    """Breadth-first order and tree parents from ``root``; returns nodes reached.
    Neighbours are scanned in index order, so a node's parent is the earliest
    discovered node of the previous level, lowest index first."""
    parent[:] = -2
    parent[root] = -1
    order[0] = root
    head, tail = 0, 1
    while head < tail:
        u = order[head]
        head += 1
        for j in range(ptr[u], ptr[u + 1]):
            w = adj[j]
            if parent[w] == -2:
                parent[w] = u
                order[tail] = w
                tail += 1
    return tail


@njit(cache=True)
def _log_centrality_root(order, parent, size):  # type: ignore[no-untyped-def]
    """Subtree sizes below every node and sum of their logarithms (Eq. 10)."""
    m = order.shape[0]
    size[:] = 1
    total = 0.0
    for i in range(m - 1, -1, -1):
        u = order[i]
        total += np.log(size[u])
        if parent[u] >= 0:
            size[parent[u]] += size[u]
    return total


@njit(cache=True)
def _tree_log_centrality(ptr, adj, log_factorial):  # type: ignore[no-untyped-def]
    """log R(v, G_N) for every node of a tree: Algorithm 1 in logarithms."""
    m = ptr.shape[0] - 1
    order = np.empty(m, np.int64)
    parent = np.empty(m, np.int64)
    size = np.empty(m, np.int64)
    _bfs(ptr, adj, 0, order, parent)
    out = np.empty(m, np.float64)
    out[0] = log_factorial - _log_centrality_root(order, parent, size)
    for i in range(1, m):
        u = order[i]
        # Eq. (12): R(u) = R(parent) * T_u / (N - T_u)
        out[u] = out[parent[u]] + np.log(size[u]) - np.log(m - size[u])
    return out


@njit(cache=True)
def _bfs_log_centrality(ptr, adj, log_factorial):  # type: ignore[no-untyped-def]
    """log R(v, T_bfs(v)) for every node of a connected graph (Eq. 24)."""
    m = ptr.shape[0] - 1
    order = np.empty(m, np.int64)
    parent = np.empty(m, np.int64)
    size = np.empty(m, np.int64)
    out = np.empty(m, np.float64)
    for v in range(m):
        _bfs(ptr, adj, v, order, parent)
        out[v] = log_factorial - _log_centrality_root(order, parent, size)
    return out


@dataclass(frozen=True)
class SourceEstimate:
    """Outcome of :func:`rumor_centrality`."""

    nodes: NDArray[np.int64]  #: the infected nodes, sorted
    log_centrality: NDArray[np.float64]  #: natural log of R for each of ``nodes``
    centers: NDArray[np.int64]  #: every node with the largest rumor centrality
    source: int  #: the estimate: one of ``centers``, drawn uniformly at random
    is_tree: bool  #: whether the infected nodes form a tree (else BFS trees were used)

    def centrality(self) -> NDArray[np.float64]:
        """R itself; overflows to ``inf`` beyond roughly 170 infected nodes."""
        with np.errstate(over="ignore"):
            return np.asarray(np.exp(self.log_centrality))


def rumor_centrality(graph: StaticGraph, infected: Any = None, *, seed: int = 0) -> SourceEstimate:
    """Estimate the source of a spread from the set of nodes it has reached.

    ``infected`` lists the nodes that have the rumor (default: every node of
    ``graph``); they must form a connected subgraph, as they do when a single
    source spreads over the edges.  If that subgraph is a tree, rumor
    centrality is exact (Shah & Zaman, Eq. 10, O(N)); otherwise each node is
    scored on a breadth-first tree rooted at itself (Eq. 24, O(N * edges)).
    A graph can have several breadth-first trees from the same root and the
    paper does not say which to take; here neighbours are visited in order of
    node index.

    Ties for the largest centrality are broken uniformly at random, as in the
    paper (Eqs. 6 and 24), using ``seed``; ``centers`` lists all tied nodes.
    On a tree ties are found exactly: by Eq. (12) a neighbour u of a rumor
    center ties with it exactly when its subtree holds N / 2 nodes, and by
    Proposition 1 there is no other way to tie.  On other graphs the values
    come from different trees and are compared as floating-point logarithms;
    values within 1e-9 (relative) of the largest are treated as tied.
    """
    if graph.kind != "static" or graph.directed:
        raise ValueError("rumor centrality is defined for undirected static graphs")
    n = graph.n_nodes
    nodes = (np.arange(n, dtype=np.int64) if infected is None
             else np.unique(np.asarray(infected, np.int64)))
    if nodes.size == 0:
        raise ValueError("no infected nodes")
    if nodes[0] < 0 or nodes[-1] >= n:
        raise ValueError("infected node outside [0, n_nodes)")
    m = int(nodes.size)
    local = np.full(n, -1, np.int64)
    local[nodes] = np.arange(m)
    ptr, adj = _induced(graph.indptr, graph.indices, nodes, local)
    order = np.empty(m, np.int64)
    parent = np.empty(m, np.int64)
    if _bfs(ptr, adj, 0, order, parent) != m:
        raise ValueError("the infected nodes are not connected; a single source cannot "
                         "have produced them")
    is_tree = adj.size == 2 * (m - 1)
    log_factorial = float(gammaln(m + 1))
    logs = (_tree_log_centrality(ptr, adj, log_factorial) if is_tree
            else _bfs_log_centrality(ptr, adj, log_factorial))
    if is_tree:
        top = int(np.argmax(logs))
        _bfs(ptr, adj, top, order, parent)
        size = np.empty(m, np.int64)
        _log_centrality_root(order, parent, size)
        tied = [top] + [int(u) for u in adj[ptr[top]:ptr[top + 1]] if 2 * size[u] == m]
        centers = nodes[np.sort(np.asarray(tied, np.int64))]
    else:
        best = float(logs.max())
        centers = nodes[logs >= best - 1e-9 * max(1.0, abs(best))]
    source = int(centers[generator(seed).integers(centers.size)])
    return SourceEstimate(nodes, logs, centers, source, bool(is_tree))
