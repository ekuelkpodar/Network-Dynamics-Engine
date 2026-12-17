"""Results for the backgammon model (PM-473, Ritort, 'Glassiness in a model
without energy barriers', Phys. Rev. Lett. 75, 1190 (1995)).

* :func:`backgammon_static_energy`: the equilibrium energy per particle for
  large N, u = -2 e^(2 beta) / (y e^y) with y the root of
  e^(2 beta) - 1 = (y - 1) e^y (Eq. 8 and the text after it); -2/e at
  infinite temperature and -2 at zero;
* :func:`backgammon_ground_time`: the source's fit of the typical time to
  reach the ground state at T = 0, tau = 0.39 exp(0.67 N) sweeps;
* :func:`backgammon_decay_time`: Eq. (10), the time for the energy to fall
  from u0 to u at T = 0 for large N, t = int exp(2 / (2 + u)) du.
"""

from __future__ import annotations

import math

from scipy.integrate import quad
from scipy.optimize import brentq

__all__ = ["backgammon_decay_time", "backgammon_ground_time", "backgammon_static_energy"]


def backgammon_static_energy(t: float) -> float:
    """u(T) for N to infinity."""
    if t == math.inf:
        return -2.0 / math.e
    if t <= 0:
        return -2.0
    beta = 1.0 / t
    if 2.0 * beta > 600:
        return -2.0
    a = math.exp(2.0 * beta) - 1.0
    y = brentq(lambda v: (v - 1.0) * math.exp(v) - a, 1.0, 2.0 * beta + 2.0)
    return -2.0 * math.exp(2.0 * beta - y) / y


def backgammon_ground_time(n: int) -> float:
    """0.39 exp(0.67 N)."""
    return 0.39 * math.exp(0.67 * n)


def backgammon_decay_time(u0: float, u: float) -> float:
    """Eq. (10): the integral of exp(2 / (2 + u)) from u0 down to u, taken positive."""
    return float(abs(quad(lambda v: math.exp(2.0 / (2.0 + v)), u, u0)[0]))
