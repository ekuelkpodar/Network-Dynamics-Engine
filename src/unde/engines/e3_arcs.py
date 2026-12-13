"""Non-backtracking walks for engine E3 (``LinearRule.no_return``).

A non-backtracking random walk never goes back along the link it has just
used: from v, reached from u, it moves to a neighbour of v other than u, all
equally likely; its first step goes to any neighbour.  It is a Markov chain
on the directed links of the graph (Alon, Benjamini, Lubetzky, Sodin 2007,
Sec. 1.2): P[(u, v) -> (v, w)] = 1 / (deg(v) - 1) for w != u.

This module holds the sampled walk (:func:`walk_no_return`, a Numba kernel
shared by single runs and ensembles) and the matrices that move the exact
probability of every directed link (:func:`arc_operators`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numba import njit, prange
from numpy.typing import NDArray

from ..substrates.static import StaticGraph
from .rng import randint, seed_state


def check_no_return(graph: StaticGraph, what: str) -> None:
    """Raise unless a non-backtracking walk is defined everywhere on ``graph``."""
    if graph.directed or graph.weights is not None:
        raise ValueError(f"{what} is defined for undirected networks without link weights")
    if graph.n_nodes == 0 or int(graph.out_degree.min()) < 2:
        raise ValueError(f"{what} needs every node to have at least two neighbours "
                         "(at a node with one the walker could only turn back)")
    tail = np.repeat(np.arange(graph.n_nodes), graph.out_degree)
    if np.any(tail == graph.indices):
        raise ValueError(f"{what} is defined for networks without self-loops")


def arc_operators(graph: StaticGraph) -> tuple[sp.csr_array, sp.csr_array, sp.csr_array]:
    """Matrices ``(lift, step, project)`` over the directed links (arcs).

    Arc a is the a-th stored link, from ``tail[a]`` to ``head[a]``.  ``lift``
    turns node probabilities into arc probabilities after the first step
    (each arc out of u gets a share 1 / deg(u)); ``step`` is the transition
    matrix of the non-backtracking chain, applied to a column of arc
    probabilities; ``project`` sums arc probabilities at the node an arc leads
    to.  The probability of the walker's node after k >= 1 steps is
    ``project @ step^(k-1) @ lift @ x``.
    """
    n = int(graph.n_nodes)
    deg = np.asarray(graph.out_degree, np.int64)
    indptr = np.asarray(graph.indptr, np.int64)
    head = np.asarray(graph.indices, np.int64)
    n_arcs = head.size
    tail = np.repeat(np.arange(n, dtype=np.int64), deg)
    arcs = np.arange(n_arcs, dtype=np.int64)
    lift = sp.csr_array((1.0 / deg[tail], (arcs, tail)), shape=(n_arcs, n))
    project = sp.csr_array((np.ones(n_arcs), (head, arcs)), shape=(n, n_arcs))
    # successors of arc a = (u, v): all arcs out of v, except the one back to u
    count = deg[head]
    src = np.repeat(arcs, count)
    offset = np.arange(src.size, dtype=np.int64) - np.repeat(np.cumsum(count) - count, count)
    dst = indptr[head[src]] + offset
    keep = head[dst] != tail[src]
    src, dst = src[keep], dst[keep]
    step = sp.csr_array((1.0 / (deg[head[src]] - 1.0), (dst, src)), shape=(n_arcs, n_arcs))
    return lift, step, project


def arc_iterate(ops: tuple[sp.csr_array, sp.csr_array, sp.csr_array], memory: dict[str, Any],
                x: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    """One step of the exact distribution.  ``memory`` keeps the arc
    probabilities between calls.  Returns the node probabilities and the L1
    change of the arc probabilities (infinite at the first step, which has no
    earlier arc probabilities to compare with)."""
    lift, step, project = ops
    if "arcs" not in memory:
        memory["arcs"] = np.asarray(lift @ x, np.float64)
        change = float("inf")
    else:
        new = np.asarray(step @ memory["arcs"], np.float64)
        change = float(np.abs(new - memory["arcs"]).sum())
        memory["arcs"] = new
    return np.asarray(project @ memory["arcs"], np.float64), change


@njit(cache=True)
def walk_no_return(pos, prev, step0, n_steps, indptr, indices, visits, first, path, rng):  # type: ignore[no-untyped-def]
    """Take ``n_steps`` non-backtracking steps from ``pos``; ``prev`` is the
    node the walker came from (-1 before its first step).  ``visits`` and
    ``first`` (first-visit step, -1 if never) are updated; positions are
    written to ``path`` if it is long enough.  Returns the new position and
    the node before it."""
    u = pos
    p = prev
    for i in range(n_steps):
        lo = indptr[u]
        hi = indptr[u + 1]
        if p < 0:
            nxt = indices[lo + randint(rng, hi - lo)]
        else:
            k = randint(rng, hi - lo - 1)
            nxt = -1
            for j in range(lo, hi):
                if indices[j] != p:
                    if k == 0:
                        nxt = indices[j]
                        break
                    k -= 1
        p = u
        u = nxt
        visits[u] += 1
        if first[u] < 0:
            first[u] = step0 + i + 1
        if i < path.shape[0]:
            path[i] = u
    return u, p


@njit(cache=True, parallel=True)
def walk_no_return_batch(seeds, n, start_fixed, n_steps, indptr, indices, keep_node):  # type: ignore[no-untyped-def]
    """Whole walks, one per seed.  Returns the summed visit counts, and per
    walk its final node, start node, number of distinct nodes visited, largest
    number of visits to one node, and (if ``keep_node``) first-visit steps."""
    n_real = seeds.shape[0]
    total = np.zeros(n, np.int64)
    final = np.zeros(n_real, np.int64)
    start = np.zeros(n_real, np.int64)
    distinct = np.zeros(n_real, np.int64)
    most = np.zeros(n_real, np.int64)
    node = np.full((n_real if keep_node else 1, n if keep_node else 1), np.nan, np.float32)
    for r in prange(n_real):
        rng = seed_state(seeds[r])
        s0 = start_fixed if start_fixed >= 0 else randint(rng, n)
        visits = np.zeros(n, np.int64)
        first = np.full(n, -1, np.int64)
        visits[s0] = 1
        first[s0] = 0
        u, _p = walk_no_return(s0, -1, 0, n_steps, indptr, indices, visits, first,
                               np.empty(0, np.int64), rng)
        final[r] = u
        start[r] = s0
        k = 0
        for v in range(n):
            if first[v] >= 0:
                k += 1
                if keep_node:
                    node[r, v] = first[v]
            if visits[v] > most[r]:
                most[r] = visits[v]
        distinct[r] = k
        total += visits
    return total, final, start, distinct, most, node
