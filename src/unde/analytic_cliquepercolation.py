"""Reference results for k-clique communities (PM-547).

G. Palla, I. Derenyi, I. Farkas and T. Vicsek, 'Uncovering the
overlapping community structure of complex networks in nature and
society', Nature 435 (2005) 814-818 (arXiv:physics/0506133).  A
k-clique community is the union of all k-cliques that can be reached
from one another through a series of adjacent k-cliques, two k-cliques
being adjacent when they share k - 1 nodes.

The functions here apply that definition literally, by listing every
k-clique, which is only feasible on small graphs; the engine uses the
source's faster route through maximal cliques and their overlap matrix,
and the verification tests check that the two agree.  The statistics of
the source's Table 1 and Fig. 4 are computed from a list of communities.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import combinations

__all__ = [
    "community_degrees",
    "community_memberships",
    "community_overlaps",
    "kclique_adjacency_overlap",
    "kclique_communities_by_definition",
    "shared_node_fraction",
]


def kclique_adjacency_overlap(k: int) -> int:
    """Number of nodes two k-cliques must share to be adjacent: k - 1."""
    if k < 2:
        raise ValueError("k must be at least 2")
    return k - 1


def kclique_communities_by_definition(n: int, edges: Iterable[tuple[int, int]],
                                      k: int) -> list[frozenset[int]]:
    """Every k-clique community of the graph on nodes 0..n-1, by enumerating all
    k-cliques and joining those that share k - 1 nodes.  Sorted by size, then
    by smallest member."""
    adj: list[set[int]] = [set() for _ in range(n)]
    for a, b in edges:
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    cliques: list[tuple[int, ...]] = []

    def grow(clique: list[int], candidates: list[int]) -> None:
        if len(clique) == k:
            cliques.append(tuple(clique))
            return
        for i, v in enumerate(candidates):
            grow([*clique, v], [w for w in candidates[i + 1:] if w in adj[v]])

    for v in range(n):
        grow([v], sorted(w for w in adj[v] if w > v))
    parent = list(range(len(cliques)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_face: dict[tuple[int, ...], int] = {}
    for idx, clique in enumerate(cliques):
        for face in combinations(clique, k - 1):
            if face in by_face:
                a, b = find(idx), find(by_face[face])
                if a != b:
                    parent[a] = b
            else:
                by_face[face] = idx
    groups: dict[int, set[int]] = {}
    for idx, clique in enumerate(cliques):
        groups.setdefault(find(idx), set()).update(clique)
    return sorted((frozenset(g) for g in groups.values()), key=lambda g: (-len(g), min(g)))


def community_overlaps(communities: Sequence[frozenset[int]]) -> dict[tuple[int, int], int]:
    """Overlap size s_ov of every pair of communities that share a node."""
    out: dict[tuple[int, int], int] = {}
    for a, b in combinations(range(len(communities)), 2):
        shared = len(communities[a] & communities[b])
        if shared:
            out[a, b] = shared
    return out


def community_degrees(communities: Sequence[frozenset[int]]) -> list[int]:
    """Community degree d_com of each community: how many others it overlaps."""
    deg = [0] * len(communities)
    for a, b in community_overlaps(communities):
        deg[a] += 1
        deg[b] += 1
    return deg


def community_memberships(n: int, communities: Sequence[frozenset[int]]) -> list[int]:
    """Membership number m_i of every node: how many communities it is in."""
    m = [0] * n
    for c in communities:
        for v in c:
            m[v] += 1
    return m


def shared_node_fraction(n: int, communities: Sequence[frozenset[int]]) -> float:
    """The <r> of Table 1: the fraction of a community's nodes that also belong
    to another community, averaged over communities."""
    if not communities:
        return 0.0
    m = community_memberships(n, communities)
    return sum(sum(m[v] > 1 for v in c) / len(c) for c in communities) / len(communities)
