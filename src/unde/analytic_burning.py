"""Results for graph burning (Bonato, Janssen, Roshanbin, 'How to burn a
graph', Internet Mathematics 12, 85-100 (2016); PM-499).

Graphs are given as a node count and an edge list (undirected).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Sequence

__all__ = ["burning_bounds", "burning_number", "burning_number_path", "burning_rounds",
           "ilt_graph", "is_burning_sequence", "path_burning_sequence"]


def _adjacency(n: int, edges: Iterable[tuple[int, int]]) -> list[set[int]]:
    adj: list[set[int]] = [set() for _ in range(n)]
    for u, v in edges:
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    return adj


def _distances(adj: list[set[int]], s: int) -> list[int]:
    dist = [-1] * len(adj)
    dist[s] = 0
    q = deque([s])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def burning_rounds(n: int, edges: Iterable[tuple[int, int]], sources: Sequence[int]) -> int | None:
    """Rounds the burning process takes with the given sources (source i is
    chosen in round i + 1, after the fire has spread), or ``None`` if the
    graph is not burned by the end of the sequence or a source was burned in
    an earlier round.  A source the spread reaches in its own round is
    allowed (d(x_i, x_j) = j - i in the criterion of Section 2)."""
    adj = _adjacency(n, edges)
    burned = [0] * n
    front: list[int] = []
    for t, x in enumerate(sources, start=1):
        new = []
        for u in front:
            for v in adj[u]:
                if not burned[v]:
                    burned[v] = t
                    new.append(v)
        if 0 < burned[x] < t:
            return None
        if not burned[x]:
            burned[x] = t
            new.append(x)
        front = new
        if all(burned):
            return t
    return None


def is_burning_sequence(n: int, edges: Iterable[tuple[int, int]], sources: Sequence[int]) -> bool:
    """The criterion of Section 2: d(x_i, x_j) >= j - i for i < j, and the
    balls N_{k-i}[x_i] cover all nodes (Eq. 2.1)."""
    adj = _adjacency(n, edges)
    k = len(sources)
    dist = [_distances(adj, x) for x in sources]
    for i in range(k):
        for j in range(i + 1, k):
            if 0 <= dist[i][sources[j]] < j - i:
                return False
    return all(any(0 <= dist[i][v] <= k - 1 - i for i in range(k)) for v in range(n))


def burning_number(n: int, edges: Iterable[tuple[int, int]], limit: int = 40) -> int:
    """The burning number b(G) by exhaustive search (small graphs only): the
    least k for which balls N_{k-1}[x_1], ..., N_0[x_k] cover the nodes
    (Corollary 2.3 and Eq. 2.1)."""
    if n > limit:
        raise ValueError(f"burning_number: exhaustive search is limited to {limit} nodes")
    if n == 0:
        return 0
    adj = _adjacency(n, edges)
    dist = [_distances(adj, s) for s in range(n)]
    full = (1 << n) - 1

    def balls(r: int) -> list[int]:
        return [sum(1 << v for v in range(n) if 0 <= dist[x][v] <= r) for x in range(n)]

    for k in range(1, n + 1):
        ball = [balls(k - 1 - i) for i in range(k)]
        most = [max(b.bit_count() for b in row) for row in ball]
        failed: set[tuple[int, int]] = set()

        def cover(covered: int, used: int, ball: list[list[int]] = ball, k: int = k,
                  most: list[int] = most, failed: set[tuple[int, int]] = failed) -> bool:
            if covered == full:
                return True
            if (covered, used) in failed:
                return False
            left = full & ~covered
            if sum(most[i] for i in range(k) if not used >> i & 1) < left.bit_count():
                failed.add((covered, used))
                return False
            u = (left & -left).bit_length() - 1
            for i in range(k):
                if used >> i & 1:
                    continue
                r = k - 1 - i
                for x in range(n):
                    if 0 <= dist[x][u] <= r and cover(covered | ball[i][x], used | 1 << i):
                        return True
            failed.add((covered, used))
            return False

        if cover(0, 0):
            return k
    return n


def burning_number_path(n: int) -> int:
    """Theorem 2.9: b(P_n) = ceil(sqrt(n)); also b(C_n) (Corollary 2.10)."""
    return math.isqrt(n - 1) + 1 if n > 0 else 0


def path_burning_sequence(n: int) -> list[int]:
    """The optimal burning sequence of the proof of Theorem 2.9 for the path
    v_1, ..., v_n (returned as 0-based node indices)."""
    k = burning_number_path(n)
    xs = [0] * (k + 1)
    for i in range(k - 1):
        xs[k - i] = n - i * i - i
    xs[1] = n - (k - 1) ** 2 - (k - 1) if n >= (k - 1) ** 2 + k else 1
    return [x - 1 for x in xs[1:]]


def burning_bounds(n: int, edges: Iterable[tuple[int, int]]) -> tuple[int, int]:
    """Lemma 2.11 for a connected graph: ceil(sqrt(d + 1)) <= b(G) <= r + 1."""
    adj = _adjacency(n, edges)
    ecc = [max(_distances(adj, s)) for s in range(n)]
    return burning_number_path(max(ecc) + 1), min(ecc) + 1


def ilt_graph(n: int, edges: Iterable[tuple[int, int]], t: int) -> tuple[int, list[tuple[int, int]]]:
    """The Iterated Local Transitivity graph G_t (Section 4): at each step
    every node x gets a clone x' joined to x and to all neighbours of x."""
    adj = _adjacency(n, edges)
    for _ in range(t):
        m = len(adj)
        new = [set(s) for s in adj] + [set() for _ in range(m)]
        for x in range(m):
            for y in [x, *adj[x]]:
                new[m + x].add(y)
                new[y].add(m + x)
        adj = new
    return len(adj), sorted((u, v) for u in range(len(adj)) for v in adj[u] if u < v)
