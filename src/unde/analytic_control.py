"""Exact results for distributed asynchronous shortest paths (PM-300).

Bertsekas, 'Distributed Dynamic Programming' (1982), Example 1.  On a
directed graph with positive link lengths a_ij and destination node 1 (here:
any chosen node), the shortest distances d* solve d*_i = min_j (a_ij + d*_j)
over the out-neighbours j of i, d*_destination = 0 (Eq. 6).  With the mapping
T(J)(i) = min_j (a_ij + J(j)), T(J)(destination) = 0 (Eqs. 4 and 8):

* T^k applied to the upper start (infinite everywhere, 0 at the destination,
  Eq. 17b) is the length of the shortest path of at most k links, and equals
  d* for k >= n (proof of Proposition 2);
* T^k applied to the lower start (0 everywhere, Eq. 17a) is the length of
  the shortest walk that takes k links or ends at the destination earlier,
  and equals d* from some k on that depends on the link lengths;
* started anywhere between the two, with any timing of computations and
  transmissions, every estimate stays between the two sequences (Eq. 21).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.csgraph import dijkstra

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

__all__ = [
    "bellman_ford_iterate",
    "bellman_ford_rounds",
    "shortest_distances_to",
]


def _links(graph: Any) -> tuple[Ints, Ints, Floats]:
    """Tail, head and length of every link i -> j (an undirected link counts
    in both directions; the length is the link weight, or 1)."""
    a = sp.csr_array(graph.to_scipy())
    a.sort_indices()
    tails = np.repeat(np.arange(a.shape[0], dtype=np.int64), np.diff(a.indptr))
    return tails, a.indices.astype(np.int64), a.data.astype(np.float64)


def shortest_distances_to(graph: Any, destination: int) -> Floats:
    """d*: the length of the shortest path from every node to ``destination``
    along the links (Dijkstra's algorithm); infinite where there is no path."""
    a = sp.csr_array(graph.to_scipy())
    out: Floats = np.asarray(dijkstra(sp.csr_array(a.T), directed=True, indices=int(destination)),
                             np.float64)
    return out


def _apply(tails: Ints, heads: Ints, lengths: Floats, j: Floats, destination: int) -> Floats:
    """T(J): the smallest of (link length + J at the head) per node, 0 at the destination."""
    new = np.full(j.size, np.inf)
    np.minimum.at(new, tails, lengths + j[heads])
    new[destination] = 0.0
    return new


def _start(n: int, destination: int, start: str) -> Floats:
    if start not in ("infinite", "zero"):
        raise ValueError("start must be 'infinite' or 'zero'")
    j = np.full(n, np.inf) if start == "infinite" else np.zeros(n)
    j[destination] = 0.0
    return j


def bellman_ford_iterate(graph: Any, destination: int, rounds: int, start: str = "infinite") -> Floats:
    """T^rounds applied to the upper start (``infinite``, Eq. 17b) or the
    lower start (``zero``, Eq. 17a): the estimates after that many
    synchronous rounds."""
    tails, heads, lengths = _links(graph)
    j = _start(int(graph.n_nodes), int(destination), start)
    for _ in range(int(rounds)):
        j = _apply(tails, heads, lengths, j, int(destination))
    return j


def bellman_ford_rounds(graph: Any, destination: int) -> int:
    """The smallest k with T^k(upper start) = T^(k+1)(upper start): the
    number of synchronous rounds after which every estimate is final when
    all start at infinity.  It is the largest number of links on a shortest
    path with the fewest links, and at most n - 1."""
    tails, heads, lengths = _links(graph)
    n = int(graph.n_nodes)
    j = _start(n, int(destination), "infinite")
    for k in range(n):
        new = _apply(tails, heads, lengths, j, int(destination))
        if np.array_equal(new, j):
            return k
        j = new
    raise ValueError("the estimates did not settle within n rounds")  # impossible with positive lengths
