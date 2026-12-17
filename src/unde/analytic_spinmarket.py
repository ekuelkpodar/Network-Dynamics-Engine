"""Results for the spin model of markets (PM-451, Bornholdt, 'Expectation
bubbles in a spin model of markets: intermittency from frustration across
scales', Int. J. Mod. Phys. C 12, 985 (2001)).

With alpha = 0 the model is the Ising model with heat-bath dynamics; on the
square lattice its critical temperature is Tc = 2 / ln(1 + sqrt 2) = 2.269
(quoted in the source) and its spontaneous magnetisation below Tc is
Onsager's (1 - sinh(2J/T)^-4)^(1/8).

* :func:`spin_market_critical_temperature`;
* :func:`spin_market_ising_magnetization`.
"""

from __future__ import annotations

import math

__all__ = ["spin_market_critical_temperature", "spin_market_ising_magnetization"]


def spin_market_critical_temperature(j: float = 1.0) -> float:
    """Tc = 2 J / ln(1 + sqrt 2)."""
    return 2.0 * j / math.log(1.0 + math.sqrt(2.0))


def spin_market_ising_magnetization(t: float, j: float = 1.0) -> float:
    """|M| of the square-lattice Ising model at temperature t (0 above Tc)."""
    if t >= spin_market_critical_temperature(j):
        return 0.0
    return float((1.0 - math.sinh(2.0 * j / t) ** -4) ** 0.125)
