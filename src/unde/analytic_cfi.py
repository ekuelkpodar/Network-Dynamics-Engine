"""Constructions of Cai, Fürer, Immerman, 'An optimal lower bound on the
number of variables for graph identification', Combinatorica 12, 389-410
(1992), for PM-496 (colour-refinement rule).

``cfi_gadget(k)`` is the graph X_k of Section 6 and ``cfi_graph(T, t)`` is
X(T) with t twisted edges (t = 0: X(T); t = 1: X~(T)).  Vertices carry
colours as in the source: every vertex of X(v) inherits v's colour, the
pairs {a_i, b_i} are told apart by colour i and the middle vertices get a
colour of their own.
"""

from __future__ import annotations

from itertools import combinations

__all__ = ["cfi_gadget", "cfi_graph"]


def cfi_gadget(k: int) -> tuple[list[tuple[int, int]], list[int], list[tuple[int, int]]]:
    """X_k: vertices a_1..a_k (0..k-1), b_1..b_k (k..2k-1), then one middle
    vertex m_S per even subset S of {1..k}, joined to a_i for i in S and to
    b_i otherwise.  Returns edges, colours (pair i -> i, middle -> k) and
    the (a_i, b_i) pairs."""
    edges: list[tuple[int, int]] = []
    colours = list(range(k)) + list(range(k))
    m = 2 * k
    for size in range(0, k + 1, 2):
        for s in combinations(range(k), size):
            for i in range(k):
                edges.append((m, i if i in s else k + i))
            colours.append(k)
            m += 1
    return edges, colours, [(i, k + i) for i in range(k)]


def cfi_graph(t_edges: list[tuple[int, int]], twisted: list[int] | int = 0) -> tuple[
        int, list[tuple[int, int]], list[int]]:
    """X(T) with the edges of T listed in ``twisted`` (indices, or the first
    ``twisted`` edges if an int) twisted.  Returns (vertex count, edges,
    colours); a colour encodes (vertex of T, position in its gadget)."""
    tw = set(range(twisted)) if isinstance(twisted, int) else set(twisted)
    n_t = 1 + max(max(e) for e in t_edges)
    incident: list[list[int]] = [[] for _ in range(n_t)]
    for j, (u, v) in enumerate(t_edges):
        incident[u].append(j)
        incident[v].append(j)
    offset, edges, colours = 0, [], []
    ends: dict[tuple[int, int], tuple[int, int]] = {}  # (vertex, edge index) -> (a, b)
    for v in range(n_t):
        k = len(incident[v])
        if k < 2:
            raise ValueError("every vertex of T needs degree at least two")
        g_edges, g_col, pairs = cfi_gadget(k)
        edges += [(offset + a, offset + b) for a, b in g_edges]
        colours += [v * 1000 + c for c in g_col]
        for i, j in enumerate(incident[v]):
            ends[v, j] = (offset + pairs[i][0], offset + pairs[i][1])
        offset += len(g_col)
    for j, (u, v) in enumerate(t_edges):
        (au, bu), (av, bv) = ends[u, j], ends[v, j]
        if j in tw:
            edges += [(au, bv), (bu, av)]
        else:
            edges += [(au, av), (bu, bv)]
    return offset, edges, colours
