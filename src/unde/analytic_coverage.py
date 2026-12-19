"""Locational optimization for a mobile sensing network (J. Cortes,
S. Martinez, T. Karatas and F. Bullo, 'Coverage control for mobile sensing
networks', IEEE Trans. Robotics and Automation 20 (2004); results for
PM-464).

For sensors at P = (p_1, ..., p_n) in a region Q with density phi, the
cost of a partition W is Eq. 5, H(P, W) = sum_i int_{W_i} ||q - p_i||^2
dphi(q).  At fixed P the Voronoi partition V(P) is optimal (Eq. 7), and
the parallel axis theorem (Eq. 4), J_{V,p} = J_{V,C} + M_V ||p - C||^2,
splits H_V = H(P, V(P)) into H_V1 + H_V2 with

    H_V1 = sum_i J_{V_i, C_i},   H_V2 = sum_i M_{V_i} ||p_i - C_i||^2,

and gives the gradient dH_V/dp_i = 2 M_{V_i} (p_i - C_{V_i}).

The region is represented here by a grid of cells carrying the mass of
the density, so every integral is a sum over cells.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "coverage_assign",
    "coverage_cells",
    "coverage_centroids",
    "coverage_cost",
    "coverage_split",
]

Arr = NDArray[np.float64]


def coverage_cells(cells: int, half_width: float, sharp: float, centre: tuple[float, float]) -> tuple[Arr, Arr]:
    """The grid points of the square Q = [-w, w]^2 and the mass phi = exp(-sharp ||q - centre||^2)
    carried by each of them (the Gaussian density of the source's Fig. 2)."""
    g = np.linspace(-half_width, half_width, cells)
    x, y = np.meshgrid(g, g, indexing="ij")
    q = np.column_stack((x.ravel(), y.ravel()))
    d2 = (q[:, 0] - centre[0]) ** 2 + (q[:, 1] - centre[1]) ** 2
    return q, np.exp(-sharp * d2) * (2 * half_width / (cells - 1)) ** 2


def coverage_assign(p: Arr, q: Arr) -> NDArray[np.int64]:
    """The Voronoi partition: the index of the nearest sensor to each cell."""
    d = ((q[:, None, :] - p[None, :, :]) ** 2).sum(axis=2)
    return np.asarray(np.argmin(d, axis=1), dtype=np.int64)


def coverage_cost(p: Arr, q: Arr, mass: Arr, owner: NDArray[np.int64]) -> float:
    """Eq. 5: H(P, W) = sum_i int_{W_i} ||q - p_i||^2 dphi(q), for the partition given by ``owner``."""
    d2 = ((q - p[owner]) ** 2).sum(axis=1)
    return float(np.sum(mass * d2))


def coverage_centroids(p: Arr, q: Arr, mass: Arr, owner: NDArray[np.int64]) -> tuple[Arr, Arr]:
    """The mass M_{W_i} and centroid C_{W_i} of each region; an empty region keeps its sensor."""
    n = len(p)
    m = np.bincount(owner, weights=mass, minlength=n)
    c = np.stack([np.bincount(owner, weights=mass * q[:, k], minlength=n) for k in (0, 1)], axis=1)
    out = np.where(m[:, None] > 0, c / np.where(m[:, None] > 0, m[:, None], 1.0), p)
    return m, out


def coverage_split(p: Arr, q: Arr, mass: Arr, owner: NDArray[np.int64]) -> tuple[float, float]:
    """The parallel-axis split of Eq. 4: (H_V1, H_V2) = (sum_i J_{W_i, C_i},
    sum_i M_{W_i} ||p_i - C_i||^2), whose sum is H(P, W)."""
    m, c = coverage_centroids(p, q, mass, owner)
    j1 = float(np.sum(mass * ((q - c[owner]) ** 2).sum(axis=1)))
    j2 = float(np.sum(m * ((p - c) ** 2).sum(axis=1)))
    return j1, j2
