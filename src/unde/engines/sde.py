"""Fixed-step integration of stochastic differential equations.

For systems of engine E4 whose source equation has a white-noise term,

    dy_i/dt = f_i(t, y) + b_i(t, y) xi_i(t),

with independent Gaussian white noises xi_i of unit strength,
<xi_i(t) xi_j(t')> = delta_ij delta(t - t'), read in the Stratonovich sense.

The method is the stochastic Heun scheme (Euler predictor, trapezoidal
corrector with the same Wiener increment in both stages):

    y*      = y + f(t, y) h + b(t, y) dW
    y(t+h)  = y + [f(t, y) + f(t+h, y*)] h / 2 + [b(t, y) + b(t+h, y*)] dW / 2

with dW_i independent normal numbers of variance h.  It converges to the
Stratonovich solution; when each b_i depends on y_i only (as it does when
every component has its own noise multiplying its own value) the pathwise
error is of first order in h.  For an equation meant in the Ito sense the
drift has to be converted before this integrator is used.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

Vec = NDArray[np.float64]
Field = Callable[[float, Vec, dict[str, Any]], Vec]


def heun_steps(t0: float, t1: float, dt: float) -> int:
    """Number of equal steps no longer than ``dt`` that cover [t0, t1]."""
    return max(1, math.ceil((t1 - t0) / dt - 1e-9))


def heun_stratonovich(drift: Field, noise: Field, y: Vec, t0: float, t1: float, n_steps: int,
                      rng: np.random.Generator, ctx: dict[str, Any]) -> Vec:
    """Integrate from ``t0`` to ``t1`` in ``n_steps`` equal steps; returns y(t1).

    Each step draws one standard normal number per component from ``rng``
    (``rng.standard_normal(y.size)``), in order, so a caller that knows the
    seed can rebuild the Wiener path that was used.
    """
    h = (t1 - t0) / n_steps
    root = math.sqrt(h)
    y = np.array(y, np.float64)
    for k in range(n_steps):
        t = t0 + k * h
        dw = root * rng.standard_normal(y.size)
        f0, b0 = drift(t, y, ctx), noise(t, y, ctx)
        trial = y + f0 * h + b0 * dw
        f1, b1 = drift(t + h, trial, ctx), noise(t + h, trial, ctx)
        y = y + 0.5 * (f0 + f1) * h + 0.5 * (b0 + b1) * dw
    return y
