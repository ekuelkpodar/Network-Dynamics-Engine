"""Closed forms for Hughes' continuum crowd (PM-324).  The functions are
re-exported by :mod:`unde.analytic`.

Each function names the equation of R. L. Hughes, 'A continuum theory for
the flow of pedestrians', Transp. Res. B 36 (2002) 507-535, and the
condition under which it holds.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]

__all__ = ["hughes_capacity", "hughes_conjugate_densities", "hughes_curved_passage_constants",
           "hughes_curved_passage_density", "hughes_linear_wave_speed", "hughes_pillar_density",
           "hughes_pillar_potential"]


def hughes_capacity(speed: float, slope: float) -> tuple[float, float]:
    """Largest flow per unit width A^2/(4B) and the density A/(2B) that carries it (Eq. 3.4,
    linear speed law f = A - B rho)."""
    if speed <= 0 or slope <= 0:
        raise ValueError("speed and slope must be positive")
    return speed ** 2 / (4 * slope), speed / (2 * slope)


def hughes_conjugate_densities(flow: float, speed: float, slope: float) -> tuple[float, float]:
    """The supercritical (low) and subcritical (high) densities that carry the flow per unit
    width ``flow`` (Eqs. 3.4 and 4.9 with one pedestrian type); raises if the flow exceeds
    the capacity."""
    cap, crit = hughes_capacity(speed, slope)
    if flow > cap * (1 + 1e-12):
        raise ValueError("flow above capacity: no steady state carries it")
    root = np.sqrt(max(crit ** 2 - flow / slope, 0.0))
    return float(crit - root), float(crit + root)


def hughes_linear_wave_speed(rho: Any, speed: float, slope: float) -> Floats:
    """Speed of a small long disturbance along a straight passage, d(rho f)/d rho = A - 2 B rho
    (Eq. 3.12 in the limit of a straight passage): downstream below A/(2B) (supercritical),
    upstream above (subcritical)."""
    return np.asarray(speed - 2 * slope * np.asarray(rho, dtype=np.float64), dtype=np.float64)


def hughes_curved_passage_constants(flow: float, r_in: float, r_out: float, speed: float,
                                    slope: float) -> tuple[float, ...]:
    """The constants C of Eq. (3.7) for a total flow ``flow`` round a bend with inner and outer
    radii ``r_in`` < ``r_out`` that the crowd fills: |Q| = (C A / 2B) [r_o^2 (1 - 2C r_o/3A)
    - r_i^2 (1 - 2C r_i/3A)], keeping roots with a positive density (C r_o < A).  Two roots
    (supercritical and subcritical) for intermediate flows, none for large ones."""
    if not 0 < r_in < r_out:
        raise ValueError("need 0 < r_in < r_out")
    a3 = -(speed / (2 * slope)) * (2 / (3 * speed)) * (r_out ** 3 - r_in ** 3)
    a2 = (speed / (2 * slope)) * (r_out ** 2 - r_in ** 2)
    roots = np.roots([a3, a2, -abs(flow)])
    good = sorted(float(z.real) for z in roots
                  if abs(z.imag) < 1e-9 and z.real > 0 and z.real * r_out < speed)
    return tuple(good)


def hughes_curved_passage_density(r: Any, constant: float, speed: float, slope: float) -> Floats:
    """Density across the bend, rho = (A - C r)/B (Eq. 3.6): the crowd is thinner on the outside,
    where it walks faster, because every radius takes the same time to go round."""
    return np.asarray((speed - constant * np.asarray(r, dtype=np.float64)) / slope, dtype=np.float64)


def hughes_pillar_density(x: Any, y: Any, rho_far: float, radius: float = 1.0) -> Floats:
    """Steady density round a circular pillar in an unbounded medium-density flow (Eq. 8.6 with
    f = A (rho_trans/rho)^(1/2) of Eq. 6.2 and the far-field density rho_far = (C/U)^2):
    rho = rho_far |1 - (R/z)^2|^2 with z = x + iy.  Four times rho_far at the flanks, zero
    straight in front and behind.  Holds while rho stays in (rho_trans, rho_crit]; Section 9
    treats the separated regions where it would fall below rho_trans."""
    z = (np.asarray(x, dtype=np.float64) + 1j * np.asarray(y, dtype=np.float64)) / radius
    return np.asarray(rho_far * np.abs(1 - 1 / z ** 2) ** 2, dtype=np.float64)


def hughes_pillar_potential(x: Any, y: Any, far_speed: float, radius: float = 1.0) -> Floats:
    """Travel-time potential of the same flow, phi = x (1 + R^2/(x^2 + y^2)) / U up to a constant
    (Eq. 8.5, scaled so that |grad phi| = 1/f)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return np.asarray(x * (1 + radius ** 2 / (x ** 2 + y ** 2)) / far_speed, dtype=np.float64)
