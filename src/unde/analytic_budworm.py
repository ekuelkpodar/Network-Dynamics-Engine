"""Closed forms for the spruce budworm model of PM-343 (D. Ludwig,
D. D. Jones and C. S. Holling, 'Qualitative analysis of insect outbreak
systems: the spruce budworm and forest', Journal of Animal Ecology 47
(1978) 315-332).

The budworm alone obeys

    dB/dt = r_B B (1 - B / K_B) - beta B^2 / (alpha^2 + B^2),      (Eq. 3)

and in the scaled density mu = B / alpha, with scaled time
t' = (beta / alpha) t, that is

    dmu/dt' = R mu (1 - mu / Q) - mu^2 / (1 + mu^2),               (Eq. 9)

with R = alpha r_B / beta and Q = K_B / alpha (Eq. 8).  The functions
here give R and Q from the field parameters, the non-zero equilibria of
Eq. 9, the curve of folds that bounds the region of three equilibria,
and its cusp.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


def budworm_scaled_growth(budworm_growth: float, half_density: float, predation: float,
                          surface: float) -> float:
    """R = alpha' r_B S / beta, the scaled budworm growth rate (Eq. 15).

    The half-saturation density of the birds rises with the forest,
    alpha = alpha' S, so a bigger forest means a bigger R.
    """
    return float(half_density * budworm_growth * surface / predation)


def budworm_scaled_capacity(capacity: float, half_density: float) -> float:
    """Q = K' / alpha', the scaled carrying capacity (Eq. 15).

    Both the capacity and the half-saturation density are proportional
    to the branch surface, so Q does not move as the forest grows.
    """
    return float(capacity / half_density)


def budworm_consumption_ratio(consumption: float, capacity: float, energy_growth: float,
                              energy_capacity: float) -> float:
    """M = P K' / (r_E K_E), the energy drain of a full outbreak (Eq. 17)."""
    return float(consumption * capacity / (energy_growth * energy_capacity))


def budworm_forest_can_balance(ratio: float) -> bool:
    """Whether the trees can hold an equilibrium against a full outbreak.

    Eq. 17 has a root only for M <= 1/4; above that a budworm outbreak
    must drive the energy reserve down.
    """
    return bool(ratio <= 0.25)


def budworm_balance(mu: NDArray[np.float64] | float, growth: float,
                    capacity: float) -> NDArray[np.float64]:
    """R (1 - mu / Q) - mu / (1 + mu^2): zero at the non-zero equilibria of Eq. 9."""
    m = np.asarray(mu, dtype=np.float64)
    return np.asarray(growth * (1.0 - m / capacity) - m / (1.0 + m * m), dtype=np.float64)


def budworm_equilibria(growth: float, capacity: float) -> tuple[float, ...]:
    """The positive equilibria of Eq. 9, in increasing order.

    Clearing the denominators turns the balance into the cubic
    mu^3 - Q mu^2 + (1 + Q / R) mu - Q = 0.
    """
    if growth <= 0.0 or capacity <= 0.0:
        return ()
    roots = np.roots([1.0, -capacity, 1.0 + capacity / growth, -capacity])
    real = sorted(float(z.real) for z in roots if abs(z.imag) < 1e-7 * max(1.0, abs(z.real))
                  and z.real > 0.0)
    kept: list[float] = []
    for value in real:  # a double root comes back as two nearly equal numbers
        if not kept or value - kept[-1] > 1e-7 * max(1.0, value):
            kept.append(value)
    return tuple(kept)


def budworm_is_bistable(growth: float, capacity: float) -> bool:
    """Whether Eq. 9 has the three equilibria of the outbreak picture."""
    return len(budworm_equilibria(growth, capacity)) == 3


def budworm_critical_growth(mu: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """R = 2 mu^3 / (1 + mu^2)^2 along the curve of folds (Eq. A3)."""
    m = np.asarray(mu, dtype=np.float64)
    return np.asarray(2.0 * m**3 / (1.0 + m * m) ** 2, dtype=np.float64)


def budworm_critical_capacity(mu: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """Q = 2 mu^3 / (mu^2 - 1) along the curve of folds (Eq. A4)."""
    m = np.asarray(mu, dtype=np.float64)
    return np.asarray(2.0 * m**3 / (m * m - 1.0), dtype=np.float64)


def budworm_cusp() -> tuple[float, float, float]:
    """The cusp of the fold curve: mu = sqrt(3), R = 3^(3/2) / 8, Q = 3^(3/2).

    The two folds meet there, and the appendix gives the slope
    dR/dQ = -1/16 of the curve at that point.
    """
    root = math.sqrt(3.0)
    return root, root**3 / 8.0, root**3


def budworm_folds(capacity: float) -> tuple[float, ...]:
    """The values of R at which equilibria of Eq. 9 appear or vanish, at a given Q.

    Solving Q = 2 mu^3 / (mu^2 - 1) for mu > 1 gives the fold densities;
    the lower R is where the outbreak equilibrium appears and the upper
    one is where the endemic equilibrium disappears, so an outbreak
    needs R above the upper value.  Below the cusp capacity there are
    no folds and the equilibrium is unique.
    """
    if capacity <= budworm_cusp()[2]:
        return ()
    roots = np.roots([2.0, -capacity, 0.0, capacity])
    real = sorted(float(z.real) for z in roots if abs(z.imag) < 1e-9 and z.real > 1.0)
    return tuple(sorted(float(budworm_critical_growth(m)) for m in real))


def budworm_fold_slope(mu: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """dR/dQ along the fold curve: -(mu^2 - 1)^2 / (1 + mu^2)^3.

    Both dR/dmu and dQ/dmu carry a factor mu^2 - 3, which cancels, so
    the slope is finite at the cusp and equals -1/16 there, the value
    the appendix gives.
    """
    m = np.asarray(mu, dtype=np.float64)
    return np.asarray(-((m * m - 1.0) ** 2) / (1.0 + m * m) ** 3, dtype=np.float64)
