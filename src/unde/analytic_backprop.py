"""Back-propagation in a layered network (D. E. Rumelhart, G. E. Hinton and
R. J. Williams, 'Learning representations by back-propagating errors',
Nature 323 (1986); results for PM-495).

Eq. (1): x_j = sum_i y_i w_ji (a bias is the weight from a unit always at
1); Eq. (2): y_j = 1 / (1 + e^(-x_j)); Eq. (3): E = 1/2 sum_c sum_j
(y_j,c - d_j,c)^2; Eqs. (4)-(7): dE/dy_j = y_j - d_j, dE/dx_j = dE/dy_j
y_j (1 - y_j), dE/dw_ji = dE/dx_j y_i, dE/dy_i = sum_j dE/dx_j w_ji;
Eq. (9): Delta w(t) = -eps dE/dw(t) + alpha Delta w(t-1), with dE/dw
accumulated over all cases in each sweep.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["bp_error", "bp_forward", "bp_gradients", "bp_sweep", "bp_symmetry_cases"]

Floats = NDArray[np.float64]
Weights = list[Floats]  # one (fan_in + 1) x fan_out matrix per layer, last row the bias


def bp_symmetry_cases(n: int) -> tuple[Floats, Floats]:
    """The 2^n binary input vectors and their targets: 1 when the vector is
    symmetric about its centre (Fig. 1)."""
    x = ((np.arange(2**n)[:, None] >> np.arange(n)[::-1]) & 1).astype(np.float64)
    d = np.all(x == x[:, ::-1], axis=1).astype(np.float64)[:, None]
    return x, d


def bp_forward(w: Weights, x: Floats) -> list[Floats]:
    """The outputs of every layer for every case (Eqs. 1-2), input first."""
    ys = [x]
    for m in w:
        xin = ys[-1] @ m[:-1] + m[-1]
        ys.append(1.0 / (1.0 + np.exp(-xin)))
    return ys


def bp_error(w: Weights, x: Floats, d: Floats, margin: float = 0.0) -> float:
    """Eq. (3); with a margin, an output within ``margin`` of its target
    counts as no error (the family-tree runs, Fig. 4 caption)."""
    diff = bp_forward(w, x)[-1] - d
    if margin > 0:
        diff = np.where(np.abs(diff) <= margin, 0.0, diff)
    return float(0.5 * (diff**2).sum())


def bp_gradients(w: Weights, x: Floats, d: Floats, margin: float = 0.0) -> Weights:
    """dE/dw summed over all cases by the backward pass, Eqs. (4)-(7)."""
    ys = bp_forward(w, x)
    dy = ys[-1] - d  # Eq. (4)
    if margin > 0:
        dy = np.where(np.abs(dy) <= margin, 0.0, dy)
    grads: Weights = []
    for k in range(len(w) - 1, -1, -1):
        dx = dy * ys[k + 1] * (1.0 - ys[k + 1])  # Eq. (5)
        grads.append(np.vstack([ys[k].T @ dx, dx.sum(axis=0)]))  # Eq. (6), bias row last
        dy = dx @ w[k][:-1].T  # Eq. (7)
    return grads[::-1]


def bp_sweep(w: Weights, dw: Weights, x: Floats, d: Floats, eps: float, alpha: float,
             margin: float = 0.0, decay: float = 0.0) -> tuple[Weights, Weights]:
    """One sweep through all cases: Eq. (9), then the optional weight decay
    (every weight shrunk by the fraction ``decay``, Fig. 4 caption)."""
    g = bp_gradients(w, x, d, margin)
    new_dw = [-eps * gk + alpha * dk for gk, dk in zip(g, dw, strict=True)]
    new_w = [(wk + dk) * (1.0 - decay) for wk, dk in zip(w, new_dw, strict=True)]
    return new_w, new_dw
