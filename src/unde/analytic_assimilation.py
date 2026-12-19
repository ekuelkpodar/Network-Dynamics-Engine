"""Biased assimilation and polarization (P. Dandekar, A. Goel and D. T. Lee,
'Biased assimilation, homophily, and the dynamics of polarization', PNAS 110
(2013); results for PM-358).

Opinions x in [0, 1] are updated by Eq. 2.3,

    x_i(t+1) = (w_ii x_i + x_i^b s_i) / (w_ii + x_i^b s_i + (1-x_i)^b (d_i - s_i)),

with s_i the weighted sum of the neighbours' opinions and d_i the weighted
degree; b = 0 gives DeGroot's averaging (Eq. 2.2).  Divergence is measured
by the network disagreement index (Eq. 2.1) and the global disagreement
index (Eq. 3.1).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "assimilation_gdi",
    "assimilation_ndi",
    "assimilation_step",
    "assimilation_threshold",
    "assimilation_two_island",
]

Arr = NDArray[np.float64]


def assimilation_step(x: Arr, w: Arr, b: float, self_weight: float) -> Arr:
    """One synchronous update of Eq. 2.3 for the weighted adjacency ``w`` (no self-loops)."""
    s = w @ x
    d = w.sum(axis=1)
    up = np.where(x > 0, x, 0.0) ** b * s
    dn = np.where(x < 1, 1 - x, 0.0) ** b * (d - s)
    return np.asarray((self_weight * x + up) / (self_weight + up + dn), dtype=np.float64)


def assimilation_ndi(x: Arr, w: Arr) -> float:
    """Eq. 2.1, the network disagreement index: sum over edges of w_ij (x_i - x_j)^2."""
    return float(np.sum(np.triu(w, 1) * (x[:, None] - x[None, :]) ** 2))


def assimilation_gdi(x: Arr) -> float:
    """Eq. 3.1, the global disagreement index: sum over pairs of (x_i - x_j)^2."""
    return float(np.sum(np.triu((x[:, None] - x[None, :]) ** 2, 1)))


def assimilation_threshold(s: float, b: float) -> float:
    """Eq. 2.5, the polarization threshold x(s, b) = s^(1/(1-b)) / (s^(1/(1-b)) + (1-s)^(1/(1-b)))."""
    if b == 1:
        raise ValueError("Eq. 2.5 is not defined at b = 1; the source treats b = 1 as a limiting case")
    e = 1.0 / (1.0 - b)
    return float(s**e / (s**e + (1 - s) ** e))


def assimilation_two_island(n1: int, n2: int, ps: float, pd: float) -> Arr:
    """A (n1, n2, ps, pd)-two island network of Definition 4.1 with unit weights: every node of an
    island has n ps neighbours in its own island (its nearest on a ring) and n pd in the other
    (evenly spaced), so the degrees are exactly those the definition asks for."""
    within = [round(n1 * ps), round(n2 * ps)]
    across = [round(n2 * pd), round(n1 * pd)]
    if across[0] * n1 != across[1] * n2:
        raise ValueError("the two islands disagree on how many edges run between them")
    sizes = (n1, n2)
    w = np.zeros((n1 + n2, n1 + n2))
    for isl, (n, k) in enumerate(zip(sizes, within, strict=True)):
        if k >= n or k % 2:
            raise ValueError(f"island {isl + 1} needs an even n ps, smaller than n, for the ring")
        off = 0 if isl == 0 else n1
        for i in range(n):
            for j in range(1, k // 2 + 1):  # the k nearest on a ring, half each way
                w[off + i, off + (i + j) % n] = w[off + (i + j) % n, off + i] = 1.0
    for i in range(n1):  # an evenly spaced bipartite regular graph between the islands
        for j in range(across[0]):
            k = (i * across[0] + j) % n2
            w[i, n1 + k] = w[n1 + k, i] = 1.0
    return w
