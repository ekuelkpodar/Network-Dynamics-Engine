"""Results for constraint propagation (A. K. Mackworth, 'Consistency in
networks of relations', Artificial Intelligence 8, 99-118 (1977); PM-430).

A network has n variables with finite domains {0, ..., K - 1}.  Binary
relations are boolean K x K matrices R[(i, j)] (row: value of v_i, column:
value of v_j), with R[(j, i)] = R[(i, j)].T; domains are boolean vectors.
"""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

__all__ = ["csp_ac1", "csp_ac2", "csp_ac3", "csp_arc_consistent", "csp_pc1", "csp_pc2", "csp_queens",
           "csp_relations", "csp_revise", "csp_solutions"]

Rel = dict[tuple[int, int], NDArray[np.bool_]]
Dom = list[NDArray[np.bool_]]


def csp_relations(n: int, k: int, arcs: list[tuple[int, int]],
                  pred: Callable[[int, int, int, int], bool]) -> Rel:
    """Relation matrices for the given arcs (i, j) from pred(i, j, x, y);
    both directions are stored."""
    rel: Rel = {}
    for i, j in arcs:
        m = np.array([[pred(i, j, x, y) for y in range(k)] for x in range(k)], np.bool_)
        rel[(i, j)] = m
        rel[(j, i)] = m.T.copy()
    return rel


def csp_revise(dom: Dom, rel: Rel, i: int, j: int) -> bool:
    """REVISE((i, j)) of Section 6: delete every x of D_i with no y in D_j
    such that P_ij(x, y).  Returns whether D_i changed."""
    keep = dom[i] & (rel[(i, j)] & dom[j][None, :]).any(axis=1)
    changed = bool((keep != dom[i]).any())
    dom[i] = keep
    return changed


def csp_arc_consistent(dom: Dom, rel: Rel) -> bool:
    return all(not (dom[i] & ~(rel[(i, j)] & dom[j][None, :]).any(axis=1)).any() for i, j in rel)


def csp_ac1(dom: Dom, rel: Rel) -> tuple[Dom, int]:
    """AC-1: passes over all arcs until a pass changes nothing.  Returns the
    domains and the number of REVISE calls."""
    dom = [d.copy() for d in dom]
    calls = 0
    while True:
        change = False
        for i, j in rel:
            calls += 1
            change = csp_revise(dom, rel, i, j) or change
        if not change:
            return dom, calls


def csp_ac3(dom: Dom, rel: Rel) -> tuple[Dom, int]:
    """AC-3: a queue of arcs; after a successful REVISE((k, m)) the arcs
    (i, k), i != k, i != m, are added."""
    dom = [d.copy() for d in dom]
    into: dict[int, list[int]] = {}
    for i, j in rel:
        into.setdefault(j, []).append(i)
    q = deque(rel)
    queued = set(rel)
    calls = 0
    while q:
        k, m = q.popleft()
        queued.discard((k, m))
        calls += 1
        if csp_revise(dom, rel, k, m):
            for i in into.get(k, []):
                if i != m and (i, k) not in queued:
                    q.append((i, k))
                    queued.add((i, k))
    return dom, calls


def csp_ac2(dom: Dom, rel: Rel, n: int) -> tuple[Dom, int]:
    """AC-2 (Waltz's filtering in Mackworth's form): nodes are introduced in
    order, and after node i the waves Q, Q' restore arc consistency among
    the nodes introduced so far."""
    dom = [d.copy() for d in dom]
    calls = 0
    for i in range(n):
        q = [(i, j) for j in range(i) if (i, j) in rel]
        q2 = [(j, i) for j in range(i) if (j, i) in rel]
        while q:
            while q:
                k, m = q.pop(0)
                calls += 1
                if csp_revise(dom, rel, k, m):
                    q2.extend((p, k) for p in range(i + 1) if (p, k) in rel and p != m and (p, k) not in q2)
            q, q2 = q2, []
    return dom, calls


def _full(n: int, k: int, dom: Dom, rel: Rel) -> list[list[NDArray[np.bool_]]]:
    y = [[np.ones((k, k), np.bool_) for _ in range(n)] for _ in range(n)]
    for i in range(n):
        y[i][i] = np.diag(dom[i])
    for (i, j), m in rel.items():
        y[i][j] = m.copy()
    return y


def _compose(a: NDArray[np.bool_], b: NDArray[np.bool_]) -> NDArray[np.bool_]:
    return (a.astype(np.int64) @ b.astype(np.int64)) > 0


def csp_pc1(n: int, k: int, dom: Dom, rel: Rel) -> list[list[NDArray[np.bool_]]]:
    """PC-1 (Montanari): Y_ij = Y_ij & Y_ik . Y_kk . Y_kj for all k, i, j,
    repeated until nothing changes (complete graph, all paths of length 2)."""
    y = _full(n, k, dom, rel)
    while True:
        old = [[m.copy() for m in row] for row in y]
        for kk in range(n):
            new = [[y[i][j] & _compose(_compose(y[i][kk], y[kk][kk]), y[kk][j]) for j in range(n)]
                   for i in range(n)]
            y = new
        if all((old[i][j] == y[i][j]).all() for i in range(n) for j in range(n)):
            return y


def csp_pc2(n: int, k: int, dom: Dom, rel: Rel) -> list[list[NDArray[np.bool_]]]:
    """PC-2: a queue of length-2 paths (i, k, j), i <= j, not i = k = j;
    REVISE((i, k, j)) sets Y_ij = Y_ij & Y_ik . Y_kk . Y_kj and, when it
    changes, adds the related paths S_a (i < j) or S_b (i = j)."""
    y = _full(n, k, dom, rel)
    q = deque((i, kk, j) for i in range(n) for j in range(i, n) for kk in range(n) if not (i == kk == j))
    queued = set(q)
    while q:
        i, kk, j = q.popleft()
        queued.discard((i, kk, j))
        z = y[i][j] & _compose(_compose(y[i][kk], y[kk][kk]), y[kk][j])
        if (z == y[i][j]).all():
            continue
        y[i][j] = z
        y[j][i] = z.T.copy()
        if i < j:
            rel_paths = ([(i, j, m) for m in range(i, n) if m != j] + [(m, i, j) for m in range(j + 1) if m != i]
                         + [(j, i, m) for m in range(j + 1, n)] + [(m, j, i) for m in range(i)])
        else:
            rel_paths = [(p, i, m) for m in range(n) for p in range(m + 1)
                         if not (p == i == m) and not (p == m == kk)]
        for path in rel_paths:
            a, b, c = path
            if a > c:
                path = (c, b, a)
            if path not in queued:
                q.append(path)
                queued.add(path)
    return y


def csp_solutions(n: int, dom: Dom, rel: Rel) -> list[tuple[int, ...]]:
    """All solutions by backtracking (small networks only)."""
    out: list[tuple[int, ...]] = []
    vals = [list(np.flatnonzero(d)) for d in dom]

    def go(t: tuple[int, ...]) -> None:
        i = len(t)
        if i == n:
            out.append(t)
            return
        for x in vals[i]:
            if all(rel[(j, i)][t[j], x] for j in range(i) if (j, i) in rel):
                go((*t, int(x)))

    go(())
    return out


def csp_queens(n: int) -> tuple[Dom, Rel]:
    """The n-queens network of Section 7.1: v_i is the row of the queen in
    column i (rows and columns numbered from 0)."""
    arcs = list(itertools.combinations(range(n), 2))
    rel = csp_relations(n, n, arcs, lambda i, j, x, y: x != y and abs(x - y) != abs(i - j))
    return [np.ones(n, np.bool_) for _ in range(n)], rel
