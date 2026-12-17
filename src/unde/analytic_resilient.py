"""Results of LeBlanc, Zhang, Koutsoukos, Sundaram, 'Resilient asymptotic
consensus in robust networks', IEEE J. Sel. Areas Commun. 31, 766-781
(2013), for PM-493 (resilient-consensus rule).

Graphs here are given as lists of in-neighbour sets (node i hears node j
when j is in ``inn[i]``).  The robustness checks enumerate every pair of
nonempty disjoint node sets (3^n assignments), so they are for small n.
"""

from __future__ import annotations

from itertools import product

import numpy as np

__all__ = ["rc_is_rs_robust", "rc_preferential_robust", "rc_prop1_graph", "rc_prop2_graph"]


def rc_is_rs_robust(inn: list[set[int]], r: int, s: int) -> bool:
    """Definition 13: for every pair of nonempty disjoint S1, S2, all of S1 or
    all of S2 have r in-neighbours outside their set, or together at least s
    nodes of S1 and S2 do."""
    n = len(inn)
    for lab in product((0, 1, 2), repeat=n):
        s1 = {i for i in range(n) if lab[i] == 1}
        s2 = {i for i in range(n) if lab[i] == 2}
        if not s1 or not s2:
            continue
        x1 = sum(1 for i in s1 if len(inn[i] - s1) >= r)
        x2 = sum(1 for i in s2 if len(inn[i] - s2) >= r)
        if not (x1 == len(s1) or x2 == len(s2) or x1 + x2 >= s):
            return False
    return True


def rc_prop1_graph(half: int, f: int) -> list[set[int]]:
    """The graph behind Proposition 1 (Fig. 1): two cliques of ``half`` nodes,
    each node with exactly f neighbours in the other clique (undirected);
    its connectivity is half + f - 1, yet W-MSR with parameter f fails."""
    n = 2 * half
    inn: list[set[int]] = [set() for _ in range(n)]
    for a in range(half):
        for b in range(half):
            if a != b:
                inn[a].add(b)
                inn[half + a].add(half + b)
        for k in range(f):
            b = half + (a + k) % half
            inn[a].add(b)
            inn[b].add(a)
    return inn


def rc_prop2_graph(f: int) -> tuple[list[set[int]], dict[str, list[int]]]:
    """The 2F-robust graph of Proposition 2 (Fig. 5): cliques S1, S3 of 2F
    nodes and S2 of 4F nodes; each S1 node linked to the first 2F nodes of
    S2, each S3 node to the other 2F; x1 hears all of S1 and x2 all of S3.
    Returns the in-neighbour sets and the node groups."""
    s1 = list(range(2 * f))
    s2 = list(range(2 * f, 6 * f))
    s3 = list(range(6 * f, 8 * f))
    x1, x2 = 8 * f, 8 * f + 1
    inn: list[set[int]] = [set() for _ in range(8 * f + 2)]
    for grp in (s1, s2, s3):
        for a in grp:
            inn[a] |= set(grp) - {a}
    for a in s1:
        for b in s2[:2 * f]:
            inn[a].add(b)
            inn[b].add(a)
    for a in s3:
        for b in s2[2 * f:]:
            inn[a].add(b)
            inn[b].add(a)
    inn[x1] |= set(s1)
    inn[x2] |= set(s3)
    return inn, {"S1": s1, "S2": s2, "S3": s3, "x1": [x1], "x2": [x2]}


def rc_preferential_robust(n: int, r: int, s: int, seed: int = 0) -> list[set[int]]:
    """Theorem 5's construction: start from the complete graph on 2r - 1
    nodes ((r, s)-robust by Lemma 4) and attach each new node to r + s - 1
    existing nodes chosen with probability proportional to their degree
    (preferential attachment); links are made both ways."""
    rng = np.random.default_rng(seed)
    m0 = max(2 * r - 1, r + s - 1)
    inn: list[set[int]] = [set(range(m0)) - {i} for i in range(m0)]
    for v in range(m0, n):
        deg = np.array([len(inn[i]) for i in range(v)], float)
        pick = rng.choice(v, r + s - 1, replace=False, p=deg / deg.sum())
        inn.append(set())
        for u in pick:
            inn[v].add(int(u))
            inn[int(u)].add(v)
    return inn
