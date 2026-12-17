"""Results for triadic percolation (PM-567, Sun, Radicchi, Kurths, Bianconi,
'The dynamic nature of percolation on networks with triadic interactions',
Nat. Commun. 14, 1308 (2023)), with Poisson regulatory networks.

* :func:`triadic_map`: the map of Eq. (2) for a structural network with the
  given degree sequence: from p_L^(t-1), S solves S = 1 - G1(1 - S p_L) (the
  largest root), R = 1 - G0(1 - S p_L), and
  p_L^(t) = p exp(-c- R) (1 - exp(-c+ R));
* :func:`triadic_orbit`: R^(t) for t = 1..steps from p_L^(0) = p0.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["triadic_map", "triadic_orbit"]


def _giant(degrees: NDArray[np.float64], pl: float) -> float:
    k = np.asarray(degrees, np.float64)
    mean = k.mean()
    s = 1.0
    for _ in range(10_000):
        x = 1.0 - s * pl
        new = 1.0 - float(np.mean(k * np.power(x, np.maximum(k - 1.0, 0.0)))) / mean
        if abs(new - s) < 1e-13:
            s = new
            break
        s = new
    x = 1.0 - s * pl
    return 1.0 - float(np.mean(np.power(x, k)))


def triadic_map(pl: float, degrees: NDArray[np.float64], c_pos: float, c_neg: float,
                p: float) -> tuple[float, float]:
    """(R^(t), p_L^(t)) from p_L^(t-1)."""
    r = _giant(degrees, pl)
    return r, p * float(np.exp(-c_neg * r)) * (1.0 - float(np.exp(-c_pos * r)))


def triadic_orbit(degrees: NDArray[np.float64], c_pos: float, c_neg: float, p: float, p0: float,
                  steps: int) -> NDArray[np.float64]:
    """R^(1), ..., R^(steps)."""
    out = np.empty(steps)
    pl = p0
    for t in range(steps):
        out[t], pl = triadic_map(pl, degrees, c_pos, c_neg, p)
    return out
