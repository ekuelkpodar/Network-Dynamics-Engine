"""Structural routines on CSR graphs, as Numba kernels.

These are shared: engine E10 uses them directly and engine E7 calls them to
recompute loads and component sizes after every round of failures.
All kernels expect an undirected graph (each edge stored in both directions).
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

#: number of independent accumulation blocks in :func:`shortest_path_load`; fixed so
#: that floating-point sums do not depend on the number of threads
_BLOCKS = 16


@njit(cache=True, nogil=True)
def components(indptr, indices, alive, group):  # type: ignore[no-untyped-def]
    """Connected components among ``alive`` nodes.

    An edge u-v is used only if both ends are alive and ``group[u] == group[v]``
    (pass an all-zero ``group`` to use every edge).  Returns ``(label, sizes)``:
    ``label[u]`` is the component of ``u`` (-1 if not alive), ``sizes[c]`` its size.
    """
    n = indptr.shape[0] - 1
    label = np.full(n, -1, np.int64)
    sizes = np.empty(n, np.int64)
    stack = np.empty(n, np.int64)
    n_comp = 0
    for s in range(n):
        if not alive[s] or label[s] >= 0:
            continue
        label[s] = n_comp
        stack[0] = s
        top = 1
        size = 0
        while top > 0:
            top -= 1
            u = stack[top]
            size += 1
            gu = group[u]
            for j in range(indptr[u], indptr[u + 1]):
                v = indices[j]
                if alive[v] and label[v] < 0 and group[v] == gu:
                    label[v] = n_comp
                    stack[top] = v
                    top += 1
        sizes[n_comp] = size
        n_comp += 1
    return label, sizes[:n_comp].copy()


@njit(cache=True, nogil=True)
def bond_components(indptr, indices, keep):  # type: ignore[no-untyped-def]
    """Connected components using only the stored edges with ``keep[j]`` true.

    ``keep`` is indexed like ``indices`` and must be symmetric (an undirected
    edge kept in both directions or neither).
    """
    n = indptr.shape[0] - 1
    label = np.full(n, -1, np.int64)
    sizes = np.empty(n, np.int64)
    stack = np.empty(n, np.int64)
    n_comp = 0
    for s in range(n):
        if label[s] >= 0:
            continue
        label[s] = n_comp
        stack[0] = s
        top = 1
        size = 0
        while top > 0:
            top -= 1
            u = stack[top]
            size += 1
            for j in range(indptr[u], indptr[u + 1]):
                v = indices[j]
                if keep[j] and label[v] < 0:
                    label[v] = n_comp
                    stack[top] = v
                    top += 1
        sizes[n_comp] = size
        n_comp += 1
    return label, sizes[:n_comp].copy()


@njit(cache=True, nogil=True)
def reverse_edge_index(indptr, indices):  # type: ignore[no-untyped-def]
    """For each stored edge j = (u -> v), the position of (v -> u).  Needs sorted rows."""
    n = indptr.shape[0] - 1
    rev = np.empty(indices.shape[0], np.int64)
    for u in range(n):
        for j in range(indptr[u], indptr[u + 1]):
            v = indices[j]
            lo, hi = indptr[v], indptr[v + 1]
            while lo < hi:
                mid = (lo + hi) // 2
                if indices[mid] < u:
                    lo = mid + 1
                else:
                    hi = mid
            rev[j] = lo
    return rev


@njit(cache=True, nogil=True)
def k_core(indptr, indices, alive, k):  # type: ignore[no-untyped-def]
    """Prune ``alive`` in place to its k-core: repeatedly remove nodes with fewer
    than ``k`` alive neighbours.  Returns the number of nodes left."""
    n = indptr.shape[0] - 1
    deg = np.zeros(n, np.int64)
    queue = np.empty(n, np.int64)
    tail = 0
    left = 0
    for u in range(n):
        if alive[u]:
            left += 1
            d = 0
            for j in range(indptr[u], indptr[u + 1]):
                if alive[indices[j]]:
                    d += 1
            deg[u] = d
            if d < k:
                queue[tail] = u
                tail += 1
                alive[u] = False
    head = 0
    while head < tail:
        u = queue[head]
        head += 1
        left -= 1
        for j in range(indptr[u], indptr[u + 1]):
            v = indices[j]
            if alive[v]:
                deg[v] -= 1
                if deg[v] < k:
                    alive[v] = False
                    queue[tail] = v
                    tail += 1
    return left


@njit(cache=True, nogil=True)
def k_core_round(indptr, indices, alive, k):  # type: ignore[no-untyped-def]
    """One synchronous pruning round: remove every node that now has fewer than
    ``k`` alive neighbours.  Returns the number removed."""
    n = indptr.shape[0] - 1
    drop = np.zeros(n, np.bool_)
    removed = 0
    for u in range(n):
        if alive[u]:
            d = 0
            for j in range(indptr[u], indptr[u + 1]):
                if alive[indices[j]]:
                    d += 1
            if d < k:
                drop[u] = True
                removed += 1
    for u in range(n):
        if drop[u]:
            alive[u] = False
    return removed


@njit(cache=True, parallel=True, nogil=True)
def shortest_path_load(indptr, indices, alive, endpoints):  # type: ignore[no-untyped-def]
    """Shortest-path load of every alive node (Brandes' algorithm, unweighted).

    One unit travels between every ordered pair of distinct, mutually reachable
    alive nodes; when a pair has several shortest paths the unit is split
    equally among them.  A node's load is the total passing through it as an
    intermediate node, plus (with ``endpoints``) one unit for every path that
    starts or ends at it.
    """
    n = indptr.shape[0] - 1
    acc = np.zeros((_BLOCKS, n), np.float64)
    for b in prange(_BLOCKS):
        dist = np.empty(n, np.int64)
        sigma = np.empty(n, np.float64)
        delta = np.empty(n, np.float64)
        order = np.empty(n, np.int64)
        out = acc[b]
        for s in range(b, n, _BLOCKS):
            if not alive[s]:
                continue
            dist[:] = -1
            sigma[:] = 0.0
            delta[:] = 0.0
            dist[s] = 0
            sigma[s] = 1.0
            order[0] = s
            head, tail = 0, 1
            while head < tail:
                u = order[head]
                head += 1
                for j in range(indptr[u], indptr[u + 1]):
                    v = indices[j]
                    if not alive[v]:
                        continue
                    if dist[v] < 0:
                        dist[v] = dist[u] + 1
                        order[tail] = v
                        tail += 1
                    if dist[v] == dist[u] + 1:
                        sigma[v] += sigma[u]
            for i in range(tail - 1, 0, -1):
                w = order[i]
                coeff = (1.0 + delta[w]) / sigma[w]
                for j in range(indptr[w], indptr[w + 1]):
                    v = indices[j]
                    if alive[v] and dist[v] == dist[w] - 1:
                        delta[v] += sigma[v] * coeff
                out[w] += delta[w]
                if endpoints:
                    out[w] += 1.0
            if endpoints:
                out[s] += tail - 1
    load = np.zeros(n, np.float64)
    for b in range(_BLOCKS):
        load += acc[b]
    return load


def largest(sizes: NDArray[np.int64]) -> int:
    """Size of the largest component (0 if there is none)."""
    return int(sizes.max()) if sizes.size else 0
