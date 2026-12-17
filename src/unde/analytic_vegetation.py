"""Results for PM-377 Arid vegetation with local facilitation (Kéfi et al.,
Nature 449, 213 (2007)).

With all seeds dispersed globally (delta = 1) and no facilitation (f = 0)
every rate of the source's Methods depends only on the shares of the three
states, so on a large network the shares follow the rate equations

    drho+/dt = rho0 rho+ (b - c rho+) - m rho+,
    drho-/dt = d rho0 - r rho-,

derived here from the source's rates (the source itself analyses the
spatial model with a correlation approximation that it does not print).
"""

from __future__ import annotations

from scipy.optimize import brentq

__all__ = ["vegetation_well_mixed_equilibrium"]


def vegetation_well_mixed_equilibrium(m: float, b: float, c: float, d: float, r: float) -> tuple[float, float, float]:
    """The vegetated equilibrium (rho+, rho0, rho-) of the well-mixed rate
    equations, or (0, r / (d + r), d / (d + r)), the desert, if there is none."""
    desert = (0.0, r / (d + r), d / (d + r))

    def gap(p: float) -> float:
        rho0 = m / (b - c * p)
        return 1.0 - p - rho0 * (1.0 + d / r)

    hi = min(1.0, b / c - 1e-12) if c > 0 else 1.0
    if b <= 0.0 or gap(0.0) <= 0.0:
        return desert
    p = float(brentq(gap, 0.0, hi))
    rho0 = m / (b - c * p)
    return p, rho0, 1.0 - p - rho0
