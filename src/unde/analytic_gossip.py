"""Results for target-centred gossip (PM-415, Lind, da Silva, Andrade,
Herrmann, 'Spreading gossip in social networks', Phys. Rev. E 76, 036117
(2007)).

* :func:`gossip_exact`: with q = 1 the gossip is a breadth-first search from
  the originator inside the victim's neighbourhood, so n_f is the size of
  the originator's connected part and tau its eccentricity there;
* :func:`apollonian_network` and :func:`apollonian_counts`: the Apollonian
  network of Sec. II (Fig. 4a), with N_n = (3^(n+1) + 5) / 2 nodes and
  L_n = 3 (3^(n+1) + 1) / 2 links, on which f = 1 for every node;
* :func:`gossip_chain_time` and :func:`gossip_chain_informed`: exact means
  for a neighbourhood that is a chain of m + 1 nodes with the originator at
  one end, for the two ways of spreading with probability q of Sec. IV.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["apollonian_counts", "apollonian_network", "gossip_chain_informed", "gossip_chain_time",
           "gossip_exact"]


def gossip_exact(graph: Any, victim: int, originator: int, reach: int = 1) -> tuple[int, int]:
    """(n_f, tau) for q = 1: the nodes of the victim's neighbourhood reached
    from the originator through links inside it, and the largest number of
    steps any of them needs (breadth-first search)."""
    from .engines.e1_gossip import neighbourhood

    indptr = np.asarray(graph.indptr, np.int64)
    indices = np.asarray(graph.indices, np.int64)
    inside = neighbourhood(indptr, indices, int(victim), int(reach))
    if not inside[originator]:
        raise ValueError("the originator is not in the victim's neighbourhood")
    dist = {int(originator): 0}
    frontier = [int(originator)]
    t = 0
    while frontier:
        nxt = []
        for u in frontier:
            for v in indices[indptr[u]:indptr[u + 1]]:
                v = int(v)
                if inside[v] and v not in dist:
                    dist[v] = t + 1
                    nxt.append(v)
        if nxt:
            t += 1
        frontier = nxt
    return len(dist), t


def apollonian_network(generations: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """The Apollonian network after ``generations`` = n steps (Sec. II, Fig. 4a).

    Three linked nodes form a triangle; at n = 0 a node is put in its centre and
    linked to the three; at every later generation a node is put in each
    triangle made at the previous one and linked to its three corners.
    Returns (number of nodes, link sources, link targets, generation of every
    node, -1 for the three first nodes)."""
    if generations < 0:
        raise ValueError("generations must be at least 0")
    src = [0, 0, 1, 3, 3, 3]
    dst = [1, 2, 2, 0, 1, 2]
    gen = [-1, -1, -1, 0]
    faces = [(0, 1, 3), (1, 2, 3), (0, 2, 3)]
    n = 4
    for g in range(1, generations + 1):
        new = []
        for a, b, c in faces:
            v = n
            n += 1
            gen.append(g)
            src += [v, v, v]
            dst += [a, b, c]
            new += [(a, b, v), (b, c, v), (a, c, v)]
        faces = new
    return n, np.asarray(src, np.int64), np.asarray(dst, np.int64), np.asarray(gen, np.int64)


def apollonian_counts(generations: int) -> tuple[int, int]:
    """(N_n, L_n) = ((3^(n+1) + 5) / 2, 3 (3^(n+1) + 1) / 2), Sec. II."""
    p = 3 ** (generations + 1)
    return (p + 5) // 2, 3 * (p + 1) // 2


def gossip_chain_time(q: float, m: int) -> float:
    """Mean spreading time when every node keeps trying (Sec. IV, first way) and
    the neighbourhood is a chain of m + 1 nodes with the originator at one end:
    a sum of m geometric waits of mean 1 / q, so m / q (the source's tau / q)."""
    if not 0.0 < q <= 1.0:
        raise ValueError("q must be in (0, 1]")
    return m / q


def gossip_chain_informed(q: float, m: int) -> float:
    """Mean number of nodes that hear the gossip when each node tries only once
    (Sec. IV, second way) on the same chain: 1 + q + ... + q^m."""
    return float(sum(q ** j for j in range(m + 1)))
