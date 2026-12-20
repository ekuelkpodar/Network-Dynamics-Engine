"""Results for jigsaw percolation (PM-509).

C. D. Brummitt, S. Chatterjee, P. S. Dey and D. Sivakoff, 'Jigsaw
percolation: what social networks can collaboratively solve a
puzzle?', Ann. Appl. Probab. 25 (2015) 2013-2038 (arXiv:1207.1927v3).
"""

from __future__ import annotations

import math
from collections.abc import Iterable

__all__ = [
    "er_connectivity_half",
    "jigsaw_by_contraction",
    "jigsaw_ring_bounds",
    "jigsaw_ring_estimate_1000",
]


def jigsaw_ring_bounds(n: int) -> tuple[float, float]:
    """Theorem 1: 1 / (27 log n) <= p_c(n) <= pi^2 / (6 log n) (1 + o(1)) for an
    Erdos-Renyi people graph solving the n-cycle puzzle."""
    if n < 3:
        raise ValueError("the ring needs at least three pieces")
    return 1.0 / (27.0 * math.log(n)), math.pi ** 2 / (6.0 * math.log(n))


def jigsaw_ring_estimate_1000() -> float:
    """The critical value the source estimates from simulation for the ring of
    n = 1000 (Fig. 5a): p_c ~ 0.11."""
    return 0.11


def er_connectivity_half(n: int) -> float:
    """Remark 2: the t_n at which G(n, t_n) is connected with chance one half,
    asymptotically (log n - log log 2) / n.  A puzzle cannot be solved by a
    disconnected people graph, so p_c(n) >= t_n, with equality for the star
    puzzle."""
    return (math.log(n) - math.log(math.log(2.0))) / n


def jigsaw_by_contraction(n: int, people: Iterable[tuple[int, int]],
                          puzzle: Iterable[tuple[int, int]]) -> list[frozenset[int]]:
    """The final jigsaw clusters C_infinity by the source's 'equivalent definition
    that is simple to code': contract nodes adjacent in both graphs until no
    contraction is possible.  Sorted by size, then by smallest member."""
    label = list(range(n))

    def find(x: int) -> int:
        while label[x] != x:
            label[x] = label[label[x]]
            x = label[x]
        return x

    people_edges, puzzle_edges = list(people), list(puzzle)
    changed = True
    while changed:
        changed = False
        both = ({(min(find(a), find(b)), max(find(a), find(b))) for a, b in people_edges}
                & {(min(find(a), find(b)), max(find(a), find(b))) for a, b in puzzle_edges})
        for a, b in both:
            ra, rb = find(a), find(b)
            if ra != rb:
                label[ra] = rb
                changed = True
    groups: dict[int, set[int]] = {}
    for v in range(n):
        groups.setdefault(find(v), set()).add(v)
    return sorted((frozenset(g) for g in groups.values()), key=lambda g: (-len(g), min(g)))
