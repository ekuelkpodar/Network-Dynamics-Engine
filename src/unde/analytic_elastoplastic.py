"""Results for the elastoplastic model's plastic-event propagator (PM-351).

G. Picard, A. Ajdari, F. Lequeux and L. Bocquet, 'Elastic consequences of a
single plastic event: a step towards the microscopic modeling of the flow
of yield stress fluids', Eur. Phys. J. E 15 (2004) 371-381 (arXiv
cond-mat/0403647): the shear-stress propagator of a localized plastic
event of simple-shear symmetry in two dimensions, in reciprocal space
(Eq. 16) and real space (Eq. 17), its doubling beside a wall (Eq. 22), the
layer integrals of Eq. 18, and the drop of the force on the plates of a
strain-controlled cell of thickness H (Eq. 28).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "mean_stress_drop",
    "plate_force_drop",
    "propagator_fourier",
    "propagator_real",
    "propagator_wall",
]


def propagator_fourier(qx: ArrayLike, qy: ArrayLike) -> NDArray[np.float64]:
    """G_inf(q) = -4 qx^2 qy^2 / q^4 (Eq. 16), for q != 0."""
    x, y = np.asarray(qx, dtype=float), np.asarray(qy, dtype=float)
    q2 = x * x + y * y
    return np.asarray(-4.0 * x * x * y * y / (q2 * q2), dtype=float)


def propagator_real(x: ArrayLike, y: ArrayLike) -> NDArray[np.float64]:
    """G_inf(r, theta) = cos(4 theta) / (pi r^2) (Eq. 17), for r != 0; the shear stress
    at (x, y) is 2 mu eps0 a^2 G for an event of plastic strain eps0 over area a^2 at the
    origin."""
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    r2 = xa * xa + ya * ya
    return np.asarray(np.cos(4.0 * np.arctan2(ya, xa)) / (math.pi * r2), dtype=float)


def propagator_wall(x: ArrayLike, y: ArrayLike) -> NDArray[np.float64]:
    """Far field of an event close to a rigid wall: twice G_inf (Eq. 22, leading order in
    d / r)."""
    return 2.0 * propagator_real(x, y)


def plate_force_drop(shear_modulus: float, plastic_strain: float, area: float,
                     thickness: float) -> float:
    """Change of the force per unit length on the plates of a cell of thickness H held at
    fixed strain when one event happens anywhere in it: -2 mu eps0 a^2 / H (Eq. 28)."""
    return -2.0 * shear_modulus * plastic_strain * area / thickness


def mean_stress_drop(shear_modulus: float, plastic_strain: float, area: float,
                     thickness: float, length: float) -> float:
    """Drop of the mean shear stress, delta F / L (text after Eq. 28)."""
    return plate_force_drop(shear_modulus, plastic_strain, area, thickness) / length
