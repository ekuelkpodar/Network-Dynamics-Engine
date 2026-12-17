"""Results of Angluin, Aspnes, Eisenstat, 'A simple population protocol
for fast robust approximate majority', Distrib. Comput. 21, 87-102 (2008),
for PM-429 (approximate-majority rule).

The mean-field (large n) limit of the protocol's transition table, in
parallel time (interactions / n) and population fractions x, y, b:
x' = x (b - y), y' = y (b - x), b' = 2 x y - b (x + y).  The source fits
its simulations (Fig. 2) as about 3.03 log n parallel time from half x and
half y, and 2.55 log n from one x and one y, and proves O(n log n)
interactions (Theorem 1).
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

__all__ = ["AM_FIG2_SLOPES", "am_mean_field"]

#: Fig. 2 fits of parallel time against log n: (half x half y, one x one y).
AM_FIG2_SLOPES = (3.03, 2.55)


def am_mean_field(x0: float, y0: float, times: np.ndarray) -> np.ndarray:
    """Fractions (x, y, b) at the given parallel times from fractions x0, y0."""
    def rhs(_t: float, z: np.ndarray) -> list[float]:
        x, y, b = z
        return [x * (b - y), y * (b - x), 2 * x * y - b * (x + y)]
    sol = solve_ivp(rhs, (0.0, float(times[-1])), [x0, y0, 1.0 - x0 - y0], t_eval=times, rtol=1e-9,
                    atol=1e-12)
    return np.asarray(sol.y.T)
