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


@njit(cache=True, nogil=True)
def leaf_removal_round(indptr, indices, alive, degree, codes):  # type: ignore[no-untyped-def]
    """One pass of greedy leaf removal.

    The nodes that have exactly one alive neighbour at the start of the pass are
    visited in index order; each that is still alive and still has exactly one
    alive neighbour is removed together with that neighbour (``codes`` 0 for the
    leaf, 1 for its neighbour).  ``degree`` holds the number of alive neighbours
    of every alive node and is kept up to date.  Returns the number of nodes
    removed; 0 means no leaf is left.
    """
    n = indptr.shape[0] - 1
    leaves = np.empty(n, np.int64)
    n_leaves = 0
    for u in range(n):
        if alive[u] and degree[u] == 1:
            leaves[n_leaves] = u
            n_leaves += 1
    removed = 0
    for i in range(n_leaves):
        u = leaves[i]
        if not alive[u] or degree[u] != 1:
            continue
        v = -1
        for j in range(indptr[u], indptr[u + 1]):
            if alive[indices[j]]:
                v = indices[j]
                break
        alive[u] = False
        alive[v] = False
        codes[u] = 0
        codes[v] = 1
        for j in range(indptr[v], indptr[v + 1]):
            w = indices[j]
            if alive[w]:
                degree[w] -= 1
        removed += 2
    return removed


@njit(cache=True, nogil=True)
def _root(parent, g):  # type: ignore[no-untyped-def]
    while parent[g] != g:
        parent[g] = parent[parent[g]]
        g = parent[g]
    return g


@njit(cache=True, nogil=True)
def cut_off_regions(indptr, indices, open_, exits, starts, one_is_safe,  # type: ignore[no-untyped-def]
                    owner, base, link, chain, out):
    """The regions of open nodes around ``starts`` that contain no exit.

    Each start grows a region through nodes with ``open_`` true; the regions
    advance in turn, one node each, and merge when they meet, so the work is of
    the order of the smallest regions rather than of the whole graph.  A region
    is settled when it meets an exit (safe) or has nothing left to explore (cut
    off).  With ``one_is_safe`` the caller guarantees that at least one start can
    reach an exit, and the search stops when a single unsettled region remains
    and no other was found safe.

    ``owner`` is a reusable marker: values below ``base`` mean "not visited";
    the call uses the values ``base .. base + len(starts) - 1``.  ``link`` and
    ``chain`` are work arrays of one entry per node.  The nodes cut off are
    written to ``out``; their number is returned.
    """
    k = starts.shape[0]
    parent = np.arange(k)
    status = np.zeros(k, np.int8)  # 0 unsettled, 1 safe, 2 cut off
    top = np.empty(k, np.int64)  # nodes still to explore: a linked stack per region
    bottom = np.empty(k, np.int64)
    first = np.empty(k, np.int64)  # all nodes of the region: a linked list
    last = np.empty(k, np.int64)
    unsettled = k
    any_safe = False
    for g in range(k):
        y = starts[g]
        owner[y] = base + g
        link[y] = -1
        chain[y] = -1
        top[g] = bottom[g] = first[g] = last[g] = y
        if exits[y]:
            status[g] = 1
            any_safe = True
            unsettled -= 1
    while unsettled > 0 and not (one_is_safe and unsettled == 1 and not any_safe):
        for g in range(k):
            if parent[g] != g or status[g] != 0:
                continue
            if one_is_safe and unsettled == 1 and not any_safe:
                break
            u = top[g]
            if u < 0:
                status[g] = 2
                unsettled -= 1
                continue
            top[g] = link[u]
            for j in range(indptr[u], indptr[u + 1]):
                v = indices[j]
                if not open_[v]:
                    continue
                if owner[v] < base:
                    if exits[v]:
                        status[g] = 1
                        break
                    owner[v] = base + g
                    link[v] = top[g]
                    if top[g] < 0:
                        bottom[g] = v
                    top[g] = v
                    chain[v] = -1
                    chain[last[g]] = v
                    last[g] = v
                else:
                    h = _root(parent, owner[v] - base)
                    if h == g:
                        continue
                    if status[h] == 1:
                        status[g] = 1
                        break
                    # two unsettled regions meet: h joins g
                    parent[h] = g
                    unsettled -= 1
                    if top[h] >= 0:
                        if top[g] < 0:
                            top[g] = top[h]
                        else:
                            link[bottom[g]] = top[h]
                        bottom[g] = bottom[h]
                    chain[last[g]] = first[h]
                    last[g] = last[h]
            if status[g] == 1:
                any_safe = True
                unsettled -= 1
    count = 0
    for g in range(k):
        if parent[g] == g and status[g] == 2:
            v = first[g]
            while v >= 0:
                out[count] = v
                count += 1
                v = chain[v]
    return count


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


@njit(cache=True, nogil=True)
def _distances(indptr, indices, keep, use_keep, source, dist, queue):  # type: ignore[no-untyped-def]
    """Breadth-first distances from ``source`` (-1: not reachable), along every
    stored edge or, with ``use_keep``, along the edges with ``keep[j]`` true."""
    dist[:] = -1
    dist[source] = 0
    queue[0] = source
    head, tail = 0, 1
    while head < tail:
        u = queue[head]
        head += 1
        for j in range(indptr[u], indptr[u + 1]):
            if use_keep and not keep[j]:
                continue
            v = indices[j]
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                queue[tail] = v
                tail += 1


@njit(cache=True, nogil=True)
def limited_path_counts(indptr, indices, keep, origins, stretch, within):  # type: ignore[no-untyped-def]
    """For each origin i, the number of nodes j (i included) joined to i along
    kept edges by a path of at most ``stretch`` times the distance between i
    and j in the full graph.  ``within`` is set true on those nodes for the
    first origin.  The comparison allows a rounding error of 1e-9."""
    n = indptr.shape[0] - 1
    before = np.empty(n, np.int64)
    after = np.empty(n, np.int64)
    queue = np.empty(n, np.int64)
    counts = np.zeros(origins.shape[0], np.int64)
    within[:] = False
    for a in range(origins.shape[0]):
        _distances(indptr, indices, keep, False, origins[a], before, queue)
        _distances(indptr, indices, keep, True, origins[a], after, queue)
        c = 0
        for j in range(n):
            if after[j] >= 0 and after[j] <= stretch * before[j] + 1e-9:
                c += 1
                if a == 0:
                    within[j] = True
        counts[a] = c
    return counts


def largest(sizes: NDArray[np.int64]) -> int:
    """Size of the largest component (0 if there is none)."""
    return int(sizes.max()) if sizes.size else 0
