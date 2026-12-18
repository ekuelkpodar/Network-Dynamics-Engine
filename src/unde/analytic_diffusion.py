"""Results of Intanagonwiwat, Govindan, Estrin, Heidemann, Silva, 'Directed
diffusion for wireless sensor networking', IEEE/ACM Trans. Netw. 11, 2-16
(2003), Section III, for PM-427 (directed-diffusion rule).

The idealised setting of Section III: a square grid of N nodes in which
each node talks to its eight neighbours; n sources on the left edge and m
sinks on the right edge, spaced dn and dm hops apart around the centre;
cost is one unit per transmission and one per reception of one event from
each source to all sinks.  Omniscient multicast and diffusion use, from a
sink to a source, a diagonal link whenever it lies on a shortest path and
a horizontal one otherwise.  The closed forms of Eqs. 2-8 are evaluated
here by building those trees.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["dd_diffusion_cost", "dd_flooding_cost", "dd_grid_edges", "dd_grid_placement",
           "dd_omniscient_cost", "dd_trees"]


def dd_grid_edges(side: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Undirected edges of the side x side grid where each node reaches its
    eight neighbours (Fig. 5); node (row r, column c) is r * side + c."""
    src, dst = [], []
    for r in range(side):
        for c in range(side):
            for dr, dc in ((0, 1), (1, -1), (1, 0), (1, 1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < side and 0 <= cc < side:
                    src.append(r * side + c)
                    dst.append(rr * side + cc)
    return np.asarray(src, np.int64), np.asarray(dst, np.int64)


def dd_grid_placement(side: int, n: int, m: int, dn: int, dm: int) -> tuple[list[int], list[int]]:
    """Sources on the left edge, sinks on the right (Section III): the first
    at the centre of its edge, the i-th dn * floor(i/2) hops above it if i is
    even and below if i is odd (dm for sinks)."""
    if side < max(n * dn, m * dm):
        raise ValueError("the grid side must be at least max(n dn, m dm)")
    mid = side // 2

    def column(k: int, gap: int, col: int) -> list[int]:
        out = []
        for i in range(1, k + 1):
            off = gap * (i // 2)
            row = mid - off if i % 2 == 0 else mid + off
            out.append(row * side + col)
        return out

    return column(n, dn, 0), column(m, dm, side - 1)


def dd_flooding_cost(big_n: int, n: int) -> int:
    """Eq. 1: C_f = n N + 4 n (sqrt N - 1)(2 sqrt N - 1)."""
    s = int(big_n ** 0.5 + 0.5)
    return n * big_n + 4 * n * (s - 1) * (2 * s - 1)


def _path(side: int, sink: int, source: int) -> list[tuple[int, int]]:
    r, c = divmod(sink, side)
    rs, cs = divmod(source, side)
    links = []
    while (r, c) != (rs, cs):
        dr = int(np.sign(rs - r))
        dc = int(np.sign(cs - c))
        nr, nc = (r + dr, c + dc) if dr != 0 and abs(cs - c) >= abs(rs - r) else (r, c + dc)
        a, b = r * side + c, nr * side + nc
        links.append((min(a, b), max(a, b)))
        r, c = nr, nc
    return links


def dd_trees(side: int, sources: list[int], sinks: list[int]) -> list[set[tuple[int, int]]]:
    """T_j: the links of the tree joining source j to every sink by the
    diagonal-first rule."""
    return [{e for k in sinks for e in _path(side, k, j)} for j in sources]


def dd_omniscient_cost(side: int, sources: list[int], sinks: list[int]) -> int:
    """C_o (Eq. 2): twice the links of each source's tree, summed over sources."""
    return sum(2 * len(t) for t in dd_trees(side, sources, sinks))


def dd_diffusion_cost(side: int, sources: list[int], sinks: list[int]) -> int:
    """C_d (Eq. 6): twice the links of the union of the trees (sources send
    identical events and diffusion suppresses duplicates)."""
    union: set[tuple[int, int]] = set()
    for t in dd_trees(side, sources, sinks):
        union |= t
    return 2 * len(union)
