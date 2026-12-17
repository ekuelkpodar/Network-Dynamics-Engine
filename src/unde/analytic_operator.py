"""Results for operator spreading in random unitary circuits (PM-489, Nahum,
Vijay, Haah, 'Operator spreading in random unitary circuits', Phys. Rev. X
8, 021014 (2018)).

* :func:`operator_butterfly_speed`: v_B = (q^2 - 1) / (q^2 + 1) (Eq. 5);
* :func:`operator_diffusion_constant`: D = 2 q^2 / (q^2 + 1)^2 (Eq. 26), so
  that the front's variance grows as 2 D t;
* :func:`operator_saturated_density`: the occupation inside the operator,
  (q^2 - 1) / q^2;
* :func:`operator_otoc_exact`: the exact averaged OTOC C(x, t) of Eq. (48),
  equal to q^2 / (q^2 - 1) times the mean occupation of site x.
"""

from __future__ import annotations

import math

from scipy.stats import binom

__all__ = ["operator_butterfly_speed", "operator_diffusion_constant", "operator_otoc_exact",
           "operator_saturated_density"]


def operator_butterfly_speed(q: int) -> float:
    """(q^2 - 1) / (q^2 + 1)."""
    return (q * q - 1.0) / (q * q + 1.0)


def operator_diffusion_constant(q: int) -> float:
    """2 q^2 / (q^2 + 1)^2."""
    return 2.0 * q * q / (q * q + 1.0) ** 2


def operator_saturated_density(q: int) -> float:
    """(q^2 - 1) / q^2."""
    return (q * q - 1.0) / (q * q)


def _g(n: int, a: float, p: float) -> float:
    """sum_{k=0}^{a} C(n, k) (1 - p)^(n - k) p^k (0 for a < 0)."""
    if a < 0:
        return 0.0
    return float(binom.cdf(math.floor(a), n, p))


def operator_otoc_exact(x: int, t: int, q: int) -> float:
    """Eq. (48)."""
    p = 1.0 / (q * q + 1.0)
    xi = q ** 4 / (q ** 4 - 1.0)
    return ((1.0 - xi) * _g(t - 1, (t - x - 3) / 2, p) * _g(t - 1, (t + x - 3) / 2, p)
            + xi * _g(t - 1, (t - x - 1) / 2, p) * _g(t - 1, (t + x - 1) / 2, p))
