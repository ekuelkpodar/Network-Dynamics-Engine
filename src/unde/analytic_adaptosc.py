"""Closed-form results for the adaptive frequency oscillator of PM-575
(L. Righetti, J. Buchli and A. J. Ijspeert, "Dynamic Hebbian learning in
adaptive frequency oscillators", Physica D 216 (2006) 269-281).

The perturbation expansion of Section 2.2 is carried out for the Hopf
oscillator: the first and second order approximations of omega(t) for a
single sine input (Eqs. 40 and 41), and the deviation rate of Eq. 42,
whose zeros separate the basins that each frequency component of a
multi-frequency input attracts (Section 3.3).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

from scipy.optimize import brentq

__all__ = [
    "adaptive_osc_basin_bounds",
    "adaptive_osc_deviation_rate",
    "adaptive_osc_first_order",
    "adaptive_osc_second_order",
]


def adaptive_osc_first_order(t: float, omega0: float, omega_f: float) -> float:
    """First order term omega_1(t) of Eq. 40, for the input F = sin(omega_f t).

    The full first order approximation is ``omega0 + eps * omega_1(t)``.
    """
    if omega_f == omega0:
        raise ValueError("Eq. 40 is derived for an oscillator not yet synchronised with the input")
    return (-math.sin((omega_f - omega0) * t) / (2 * (omega_f - omega0))
            + math.sin((omega_f + omega0) * t) / (2 * (omega_f + omega0)))


def adaptive_osc_second_order(t: float, omega0: float, omega_f: float) -> float:
    """Second order term omega_2(t) of Eq. 41, for the input F = sin(omega_f t).

    The full second order approximation is
    ``omega0 + eps * omega_1(t) + eps ** 2 * omega_2(t)``.  The two terms
    linear in t are the deviation that carries omega toward the input
    frequency; their slope is the single-component case of Eq. 42.
    """
    if omega_f == omega0:
        raise ValueError("Eq. 41 is derived for an oscillator not yet synchronised with the input")
    d, s = omega_f - omega0, omega_f + omega0
    return (math.sin(2 * omega0 * t) / (16 * omega0 * d)
            - math.sin(2 * omega_f * t) / (16 * omega_f * d)
            - math.sin(2 * d * t) / (16 * d * d)
            + t / (8 * d) - t / (8 * s)
            + math.sin(2 * s * t) / (16 * s * s)
            - math.sin(2 * omega0 * t) / (16 * omega0 * s)
            + math.sin(2 * omega_f * t) / (16 * omega_f * s)
            + (math.cos(2 * omega_f * t) - 1) / (16 * omega_f * d * d)
            + (math.cos(2 * omega0 * t) - 1) / (16 * omega0 * d * d)
            + (math.cos(2 * d * t) - 1) / (16 * d**3)
            - (math.cos(s * t) - 1) / (4 * d * d * s)
            - (math.cos(d * t) - 1) / (4 * d**3)
            - (math.cos(2 * s * t) - 1) / (16 * s**3)
            - (math.cos(2 * omega_f * t) - 1) / (16 * omega_f * s * s)
            + (math.cos(2 * omega0 * t) - 1) / (16 * omega0 * s * s)
            + (math.cos(s * t) - 1) / (4 * s**3)
            - (math.cos(d * t) - 1) / (4 * s * s * d))


def adaptive_osc_deviation_rate(omega0: float, components: Sequence[tuple[float, float]],
                                mean: float = 0.0, mu: float = 1.0) -> float:
    """Deviation rate of Eq. 42, divided by eps squared.

    ``components`` are the sine components of the input as
    ``(frequency, amplitude)`` pairs, so a term ``a sin(w t)`` has complex
    Fourier amplitude ``a / (2i)`` and ``|A| ** 2 = (a / 2) ** 2``; ``mean``
    is the zero-frequency component A_0.  A positive rate carries omega
    up, a negative rate down, so the zeros of this function in omega0 are
    the boundaries between the basins of the components.
    """
    if omega0 <= 0:
        raise ValueError("the deviation of Eq. 42 is derived for a positive intrinsic frequency")
    root = math.sqrt(mu)
    rate = -mean / (2 * root * omega0)
    for freq, amp in components:
        if freq == omega0:
            raise ValueError("the deviation of Eq. 42 is singular at a frequency component of the input")
        rate += (amp / 2.0) ** 2 * omega0 / (root * (freq * freq - omega0 * omega0))
    return rate


def adaptive_osc_basin_bounds(components: Sequence[tuple[float, float]], mean: float = 0.0,
                              mu: float = 1.0) -> tuple[float, ...]:
    """Boundaries between the basins of attraction of Section 3.3.

    Between each neighbouring pair of component frequencies the deviation
    rate of Eq. 42 runs from minus to plus infinity, so it has a zero
    there; an oscillator started between two neighbouring boundaries
    converges to the component they enclose.
    """
    freqs = sorted(freq for freq, amp in components if freq > 0 and amp != 0)
    bounds = []
    for low, high in pairwise(freqs):
        def rate(w: float) -> float:
            return adaptive_osc_deviation_rate(w, components, mean=mean, mu=mu)
        span = high - low
        bounds.append(float(brentq(rate, low + 1e-9 * span, high - 1e-9 * span)))
    return tuple(bounds)
