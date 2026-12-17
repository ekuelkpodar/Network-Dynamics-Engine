"""Results for ageing by network interdependency (PM-485, Vural, Morrison,
Mahadevan, Phys. Rev. E 89, 022811 (2014), read as arXiv:1301.6375v3
'Increased network interdependency leads to aging'), with gamma1 = 0 and
d = 0.

* :func:`ageing_initial_slope_factor`: Eq. (6), <a> = 1 + P(1) / (1 - P(1, 1)),
  the initial decay rate of the vitality in units of gamma0 (1.75 for the
  neutral and 1.80 for the preferential networks in the source);
* :func:`ageing_critical_vitality`: Eq. (7), phi_c = P(1) (0.5 and 0.6 in
  the source);
* :func:`ageing_unlinked_vitality`: phi_0(t) = exp(-(gamma0 - gamma1) t), the
  expected vitality without dependencies, as the source writes it.
"""

from __future__ import annotations

import math

__all__ = ["ageing_critical_vitality", "ageing_initial_slope_factor", "ageing_unlinked_vitality"]


def ageing_initial_slope_factor(p1: float, p11: float) -> float:
    """1 + P(1) / (1 - P(1, 1))."""
    return 1.0 + p1 / (1.0 - p11)


def ageing_critical_vitality(p1: float) -> float:
    """phi_c = P(1)."""
    return p1


def ageing_unlinked_vitality(t: float, gamma0: float, gamma1: float = 0.0) -> float:
    """exp(-(gamma0 - gamma1) t)."""
    return math.exp(-(gamma0 - gamma1) * t)
