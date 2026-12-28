"""Pebbling numbers from F. R. K. Chung, 'Pebbling in hypercubes' (SIAM J.
Discrete Math. 2 (1989) 467-472), for PM-502, and an exact brute-force
pebbling number for small graphs to check them against."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from math import prod

__all__ = [
    "clique_product_pebbling_number",
    "complete_pebbling_number",
    "cube_pebbling_number",
    "cube_two_pebble_threshold",
    "distributions",
    "exact_pebbling_number",
    "path_pebbling_number",
    "path_product_pebbling_number",
    "tree_path_partition",
    "tree_pebbling_number",
]


def cube_pebbling_number(n: int, cost: int = 2) -> int:
    """Theorem 1 (cost 2) and Theorem 3 with every p_i = cost: cost^n pebbles always reach a
    vertex of the n-cube, and cost^n - 1 on its antipode do not."""
    return cost ** n


def cube_two_pebble_threshold(n: int, q: int) -> int:
    """Theorem 2 (ii): more than 2^(n+1) - q pebbles (q nodes with an odd number) bring two
    pebbles to any vertex of the n-cube; returns the least such number, 2^(n+1) - q + 1."""
    return (2 << n) - q + 1


def path_pebbling_number(edges: int) -> int:
    """Fact 4: f(P_(n+1)) = 2^n for the path with n edges."""
    return 2 ** edges


def complete_pebbling_number(t: int) -> int:
    """Fact 5: f(K_t) = t."""
    return t


def clique_product_pebbling_number(sizes: Sequence[int]) -> int:
    """Fact 7: f(K_t1 x K_t2 x ... x K_ts) = t1 t2 ... ts."""
    return prod(sizes)


def path_product_pebbling_number(edges: Sequence[int]) -> int:
    """Fact 8: f(P_(t1+1) x ... x P_(ts+1)) = 2^(t1 + ... + ts)."""
    return 2 ** sum(edges)


def tree_path_partition(adj: Sequence[Sequence[int]], root: int) -> list[int]:
    """Edge counts of the paths of a maximum path partition of the tree directed towards
    ``root`` (each vertex continues the path of its deepest child), largest first."""
    n = len(adj)
    parent = [-1] * n
    order = [root]
    seen = [False] * n
    seen[root] = True
    for u in order:
        for w in adj[u]:
            if not seen[w]:
                seen[w] = True
                parent[w] = u
                order.append(w)
    height = [0] * n
    for u in reversed(order):
        if parent[u] >= 0:
            height[parent[u]] = max(height[parent[u]], height[u] + 1)
    paths: list[int] = []
    for u in order:
        kids = sorted((w for w in adj[u] if parent[w] == u), key=lambda w: -height[w])
        start = 0 if u == root else 1   # at a non-root vertex the deepest child continues
        paths += [1 + height[w] for w in kids[start:]]
    if root != order[0] or (not paths and n > 1):
        raise ValueError("not a tree")
    return sorted(paths, reverse=True)


def tree_pebbling_number(adj: Sequence[Sequence[int]], root: int) -> int:
    """Fact 10: f(T, v) = 2^a1 + ... + 2^ar - r + 1 over a maximum path partition (the a_i
    counted in edges, which is what makes Fact 4 a special case)."""
    a = tree_path_partition(adj, root)
    return sum(2 ** x for x in a) - len(a) + 1


def distributions(n: int, m: int) -> Iterator[list[int]]:
    """Every way of putting m identical pebbles on n nodes."""
    if n == 1:
        yield [m]
        return
    for k in range(m, -1, -1):
        for rest in distributions(n - 1, m - k):
            yield [k, *rest]


def exact_pebbling_number(adj: Sequence[Sequence[int]], target: int, cost: int = 2,
                          want: int = 1, toward_only: bool = False, start: int = 1) -> int:
    """Least m such that every distribution of m pebbles can bring ``want`` pebbles to
    ``target`` (brute force over all distributions; small graphs only)."""
    from .engines.e8_pebbling import search

    m = max(start, 1)
    while True:
        if all(d[target] >= want or search([list(a) for a in adj], d, target, want, cost,
                                           toward_only)[0] is not None
               for d in distributions(len(adj), m)):
            return m
        m += 1
