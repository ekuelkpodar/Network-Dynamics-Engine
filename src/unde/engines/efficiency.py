"""Most-efficient-path routines on CSR graphs whose arcs have lengths, as Numba kernels.

The weighted counterpart of :func:`unde.engines.structural.shortest_path_load`:
every arc has a positive length, a path's length is the sum of its arcs, and
the most efficient path between two nodes is the shortest one.  Used by the
efficiency cascade of engine E7 (arc length = 1 / arc efficiency, so that the
efficiency of a path, the harmonic composition of its arcs, is 1 / its length).

The kernels expect an undirected graph (each edge stored in both directions,
with the same length both ways).
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

#: number of independent accumulation blocks; fixed so that floating-point sums
#: do not depend on the number of threads
_BLOCKS = 16

#: two path lengths closer than this, relatively, are the same length.  Lengths
#: that are mathematically equal can differ in the last bits when their arcs are
#: added in a different order; without the margin such ties would be broken at
#: random instead of sharing the unit of traffic.
TIE_RTOL = 1e-12


@njit(cache=True, nogil=True)
def _push(keys, vals, size, key, val):  # type: ignore[no-untyped-def]
    i = size
    while i > 0:
        parent = (i - 1) // 2
        if keys[parent] <= key:
            break
        keys[i] = keys[parent]
        vals[i] = vals[parent]
        i = parent
    keys[i] = key
    vals[i] = val
    return size + 1


@njit(cache=True, nogil=True)
def _pop(keys, vals, size):  # type: ignore[no-untyped-def]
    """Remove the smallest entry; returns (key, value, new size)."""
    key, val = keys[0], vals[0]
    size -= 1
    if size > 0:
        last_key, last_val = keys[size], vals[size]
        i = 0
        while True:
            child = 2 * i + 1
            if child >= size:
                break
            if child + 1 < size and keys[child + 1] < keys[child]:
                child += 1
            if keys[child] >= last_key:
                break
            keys[i] = keys[child]
            vals[i] = vals[child]
            i = child
        keys[i] = last_key
        vals[i] = last_val
    return key, val, size


@njit(cache=True, parallel=True, nogil=True)
def efficient_path_load(indptr, indices, length, alive, endpoints):  # type: ignore[no-untyped-def]
    """Load of every alive node and the summed efficiency of all pairs.

    One unit travels between every ordered pair of distinct, mutually reachable
    alive nodes along the path of smallest total ``length`` (one positive number
    per stored arc; an arc of infinite length cannot be used); when a pair has several such paths the unit is split
    equally among them (Brandes' algorithm with Dijkstra's search).  A node's
    load is the total passing through it as an intermediate node, plus (with
    ``endpoints``) one unit for every path that starts or ends at it.

    Returns ``(load, total)`` where ``total`` is the sum over ordered pairs of
    1 / (length of their shortest path); unreachable pairs add nothing.
    """
    n = indptr.shape[0] - 1
    n_arcs = indices.shape[0]
    acc = np.zeros((_BLOCKS, n), np.float64)
    eff = np.zeros(_BLOCKS, np.float64)
    for b in prange(_BLOCKS):
        dist = np.empty(n, np.float64)
        sigma = np.empty(n, np.float64)
        delta = np.empty(n, np.float64)
        done = np.empty(n, np.bool_)
        order = np.empty(n, np.int64)
        keys = np.empty(n_arcs + 1, np.float64)
        vals = np.empty(n_arcs + 1, np.int64)
        out = acc[b]
        for s in range(b, n, _BLOCKS):
            if not alive[s]:
                continue
            dist[:] = np.inf
            sigma[:] = 0.0
            delta[:] = 0.0
            done[:] = False
            dist[s] = 0.0
            sigma[s] = 1.0
            size = _push(keys, vals, 0, 0.0, s)
            tail = 0
            while size > 0:
                d, u, size = _pop(keys, vals, size)
                if done[u]:
                    continue
                done[u] = True
                order[tail] = u
                tail += 1
                for j in range(indptr[u], indptr[u + 1]):
                    v = indices[j]
                    if not alive[v] or done[v] or length[j] == np.inf:
                        continue
                    nd = d + length[j]
                    if nd < dist[v] * (1.0 - TIE_RTOL):
                        dist[v] = nd
                        sigma[v] = sigma[u]
                        size = _push(keys, vals, size, nd, v)
                    elif nd <= dist[v] * (1.0 + TIE_RTOL):
                        sigma[v] += sigma[u]
            total = 0.0
            for i in range(tail - 1, 0, -1):
                w = order[i]
                total += 1.0 / dist[w]
                coeff = (1.0 + delta[w]) / sigma[w]
                for j in range(indptr[w], indptr[w + 1]):
                    v = indices[j]
                    if alive[v] and done[v] and abs(dist[v] + length[j] - dist[w]) <= TIE_RTOL * dist[w]:
                        delta[v] += sigma[v] * coeff
                out[w] += delta[w]
                if endpoints:
                    out[w] += 1.0
            if endpoints:
                out[s] += tail - 1
            eff[b] += total
    load = np.zeros(n, np.float64)
    total_eff = 0.0
    for b in range(_BLOCKS):
        load += acc[b]
        total_eff += eff[b]
    return load, total_eff


@njit(cache=True, nogil=True)
def congested_lengths(indptr, indices, base, factor):  # type: ignore[no-untyped-def]
    """Arc lengths when node ``i`` passes traffic at a fraction ``factor[i]`` of
    its normal efficiency: the arc u-v has efficiency ``base * factor[u] *
    factor[v]`` (each end reduces it by its own factor) and length 1 / that.  A
    link of efficiency 0 gets infinite length and carries nothing."""
    n = indptr.shape[0] - 1
    out = np.empty(indices.shape[0], np.float64)
    for u in range(n):
        for j in range(indptr[u], indptr[u + 1]):
            # the product of the two factors first, so that both directions of a link get the same bits
            e = base[j] * (factor[u] * factor[indices[j]])
            out[j] = 1.0 / e if e > 0.0 else np.inf
    return out
