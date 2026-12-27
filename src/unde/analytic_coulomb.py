"""Results for Coulomb stress transfer between faults (PM-342).

R. S. Stein, 'The role of stress transfer in earthquake occurrence',
Nature 402 (1999) 605-609: the Coulomb failure stress change (Eq. 1), the
rate-and-state seismicity response to a stress step (Eq. 2, after
Dieterich 1994) and the 'time advance' of a fault's next rupture.  The
stress field of a slipping fault is not given in the review; the
plane-strain field of edge dislocations at the fault's ends, standard
linear elasticity, is used for it here.  Stresses are in bar, tension
positive; lengths in km.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "coulomb_change",
    "dieterich_mean_rate",
    "dieterich_rate",
    "fault_stress",
    "resolved_coulomb",
    "time_advance",
]

SHEAR_MODULUS = 3.0e5  # bar (30 GPa)
POISSON = 0.25


def coulomb_change(d_shear: ArrayLike, d_normal: ArrayLike, friction: float,
                   d_pore: ArrayLike = 0.0) -> NDArray[np.float64]:
    """Eq. 1: Delta sigma_f = Delta tau + mu (Delta sigma_n + Delta P), with Delta tau
    positive in the slip direction and Delta sigma_n positive when the fault is
    unclamped."""
    out: NDArray[np.float64] = np.asarray(d_shear, float) + friction * (
        np.asarray(d_normal, float) + np.asarray(d_pore, float))
    return out


def fault_stress(x: ArrayLike, y: ArrayLike, half_length: float, slip: float
                 ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """(sigma_xx, sigma_yy, sigma_xy) in bar at (x, y) km from a fault along the x axis
    from -a to a with uniform slip ``slip`` metres in +x on its +y side: two edge
    dislocations of opposite sign at the ends, in plane strain."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    d = SHEAR_MODULUS * slip / (2.0 * math.pi * (1.0 - POISSON)) / 1000.0  # bar km
    sxx = np.zeros(np.broadcast(x, y).shape)
    syy = np.zeros_like(sxx)
    sxy = np.zeros_like(sxx)
    for tip, sign in ((-half_length, -1.0), (half_length, 1.0)):
        u = x - tip
        r2 = u * u + y * y
        sxx += sign * -d * y * (3 * u * u + y * y) / r2**2
        syy += sign * d * y * (u * u - y * y) / r2**2
        sxy += sign * d * u * (u * u - y * y) / r2**2
    return sxx, syy, sxy


def resolved_coulomb(sxx: ArrayLike, syy: ArrayLike, sxy: ArrayLike, strike: float,
                     friction: float) -> NDArray[np.float64]:
    """Coulomb change on a vertical fault of strike ``strike`` (radians from the x axis)
    slipping the same way as the source fault: shear t.sigma.n and unclamping
    n.sigma.n, with t along strike and n its left normal."""
    c, s = math.cos(strike), math.sin(strike)
    sxx, syy, sxy = (np.asarray(v, float) for v in (sxx, syy, sxy))
    shear = (syy - sxx) * s * c + sxy * (c * c - s * s)
    normal = sxx * s * s + syy * c * c - 2.0 * sxy * s * c
    return coulomb_change(shear, normal, friction)


def dieterich_rate(t: ArrayLike, d_coulomb: float, a_sigma: float, aftershock_time: float,
                   background: float = 1.0) -> NDArray[np.float64]:
    """Eq. 2: R(t) = r / {[exp(-Delta sigma_f / A sigma_n) - 1] exp(-t / t_a) + 1}."""
    t = np.asarray(t, float)
    return background / ((math.exp(-d_coulomb / a_sigma) - 1.0) * np.exp(-t / aftershock_time)
                         + 1.0)


def dieterich_mean_rate(d_coulomb: float, a_sigma: float, aftershock_time: float,
                        window: float) -> float:
    """Eq. 2 averaged over the window [0, T], over r:
    1 + (t_a / T) [x + ln(1 + (e^-x - 1) e^(-T/t_a))], x = Delta sigma_f / A sigma_n."""
    x = d_coulomb / a_sigma
    return 1.0 + aftershock_time / window * (
        x + math.log1p(math.expm1(-x) * math.exp(-window / aftershock_time)))


def time_advance(d_coulomb: float, stressing_rate: float) -> float:
    """The 'time advance or delay' of the next rupture: Delta sigma_f / stressing rate
    (1 bar at 0.1 bar/yr: ten years)."""
    return d_coulomb / stressing_rate
