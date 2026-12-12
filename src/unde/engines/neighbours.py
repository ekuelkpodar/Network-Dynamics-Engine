"""Neighbour search for agents in a square box with periodic boundaries.

Shared by the agent models of engine E12 that interact within a radius.  Two
routines answer the same question, "which agents lie within ``radius`` of each
agent?", and return the same thing: a neighbour list in compressed-row form
(``indptr``, ``indices``) in which every agent's neighbours are in ascending
order and the agent itself is included.

* :func:`neighbours_brute` compares all pairs: O(N²), the reference.
* :func:`neighbours_cells` sorts the agents into square cells at least one
  radius wide (wider when the box is nearly empty) and compares only agents in the same or adjacent cells: O(N) at
  fixed density.

Both apply the same distance test to a pair, so they return identical lists,
bit for bit; a model that sums over a list in the order given therefore
produces identical trajectories with either.  Positions must lie in
[0, box) (see :func:`wrap`).  Distances use the nearest periodic image, so a
pair is counted once even when the box is smaller than twice the radius.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

#: Cells are made wider than the radius by this relative margin, so that
#: rounding in the assignment of an agent to a cell can never separate a pair
#: that the distance test would accept.
CELL_MARGIN = 1e-9

Csr = tuple[NDArray[np.int64], NDArray[np.int64]]


@njit(cache=True, nogil=True, inline="always")
def _within(xi: float, yi: float, xj: float, yj: float, box: float, r2: float) -> bool:
    """Whether the nearest periodic images of two points in [0, box) are at most sqrt(r2) apart."""
    half = 0.5 * box
    dx = xj - xi
    if dx > half:
        dx -= box
    elif dx < -half:
        dx += box
    dy = yj - yi
    if dy > half:
        dy -= box
    elif dy < -half:
        dy += box
    return dx * dx + dy * dy <= r2


@njit(cache=True, nogil=True)
def wrap(x: NDArray[np.float64], box: float) -> None:
    """Bring coordinates into [0, box) in place."""
    flat = x.ravel()
    for i in range(flat.size):
        v = flat[i] - box * np.floor(flat[i] / box)
        if v >= box or v < 0.0:  # rounding at the upper edge
            v = 0.0
        flat[i] = v


@njit(cache=True, nogil=True)
def neighbours_brute(pos: NDArray[np.float64], box: float, radius: float) -> Csr:
    """Neighbour lists by comparing every pair of agents (reference routine).
    ``pos`` must lie in [0, box)."""
    n = pos.shape[0]
    r2 = radius * radius
    indptr = np.zeros(n + 1, np.int64)
    for i in range(n):
        c = 0
        for j in range(n):
            if _within(pos[i, 0], pos[i, 1], pos[j, 0], pos[j, 1], box, r2):
                c += 1
        indptr[i + 1] = indptr[i] + c
    indices = np.empty(indptr[n], np.int64)
    for i in range(n):
        k = indptr[i]
        for j in range(n):
            if _within(pos[i, 0], pos[i, 1], pos[j, 0], pos[j, 1], box, r2):
                indices[k] = j
                k += 1
    return indptr, indices


@njit(cache=True, nogil=True)
def n_cells(box: float, radius: float, n: int) -> int:
    """Cells per side: as many as fit with a width of at least ``radius`` (plus
    the margin), but no more cells in total than about one per agent, so that a
    large, sparsely filled box does not cost memory for empty cells."""
    by_radius = np.floor(box / (radius * (1.0 + CELL_MARGIN)))
    by_count = max(3.0, np.floor(np.sqrt(float(n))))
    return int(min(by_radius, by_count))


@njit(cache=True, nogil=True)
def neighbours_cells(pos: NDArray[np.float64], box: float, radius: float) -> Csr:
    """Neighbour lists by cell lists.  ``pos`` must lie in [0, box).

    With fewer than three cells per side the adjacent cells of a cell are not
    distinct, and the routine falls back on :func:`neighbours_brute`.
    """
    n = pos.shape[0]
    m = n_cells(box, radius, n)
    if m < 3:
        return neighbours_brute(pos, box, radius)
    r2 = radius * radius
    width = box / m
    cell = np.empty(n, np.int64)
    start = np.zeros(m * m + 1, np.int64)
    for i in range(n):
        cx = min(int(pos[i, 0] / width), m - 1)
        cy = min(int(pos[i, 1] / width), m - 1)
        cell[i] = cx * m + cy
        start[cell[i] + 1] += 1
    for c in range(m * m):
        start[c + 1] += start[c]
    fill = start[:-1].copy()
    members = np.empty(n, np.int64)
    for i in range(n):  # ascending i, so every cell's members are in ascending order
        members[fill[cell[i]]] = i
        fill[cell[i]] += 1

    indptr = np.zeros(n + 1, np.int64)
    indices = np.empty(16 * n + 16, np.int64)
    k = 0
    for i in range(n):
        cx = cell[i] // m
        cy = cell[i] % m
        first = k
        for ax in range(-1, 2):
            for ay in range(-1, 2):
                c = ((cx + ax) % m) * m + (cy + ay) % m
                if k + start[c + 1] - start[c] > indices.size:
                    grown = np.empty(2 * indices.size + start[c + 1] - start[c], np.int64)
                    grown[:k] = indices[:k]
                    indices = grown
                for q in range(start[c], start[c + 1]):
                    j = members[q]
                    if _within(pos[i, 0], pos[i, 1], pos[j, 0], pos[j, 1], box, r2):
                        indices[k] = j
                        k += 1
        for a in range(first + 1, k):  # insertion sort: the rows are short
            j = indices[a]
            b = a - 1
            while b >= first and indices[b] > j:
                indices[b + 1] = indices[b]
                b -= 1
            indices[b + 1] = j
        indptr[i + 1] = k
    return indptr, indices[:k].copy()
