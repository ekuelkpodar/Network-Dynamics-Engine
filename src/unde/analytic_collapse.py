"""Closed forms for the progressive-collapse model of PM-364
(Z. P. Bazant and M. Verdure, 'Mechanics of progressive collapse:
learning from World Trade Center and building demolitions', Journal of
Engineering Mechanics 133 (2007) 308-319).

The coordinate is the depth below the original top of the tower, so the
crushing front starts at z_0 and the mass carried by the front is
m(z) = m(z_0) + integral of (1 - kappa_out) mu over the stories already
crushed (Eq. 11).  The front obeys

    d/dt { m(z) [1 - lambda] dz/dt } - m(z) g = -F_c(z)    (Eq. 12)

while it runs down into the standing stories, and

    m(y) { d/dt [(1 - lambda) dy/dt] + g } = F_c(y)        (Eq. 17)

while it runs up into the falling block above.  For constant mu,
lambda and F_c both have first integrals, Eqs. 35 and 39, which the
functions here evaluate as the constants they conserve.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


def collapse_crushing_force(crush_energy: float, compaction: float, story: float) -> float:
    """F_c = W_f / [(1 - lambda) h], the mean crushing force of one story.

    The energy W_f is dissipated over the displacement (1 - lambda) h
    that the story loses when it is crushed flat.
    """
    return float(crush_energy / ((1.0 - compaction) * story))


def collapse_triggers(mass_above: float, force: float, gravity: float = 9.81) -> bool:
    """Eq. 13: the front runs downward only if m(z_0) g exceeds F_c(z_0)."""
    return bool(mass_above * gravity > force)


def collapse_free_fall_time(height: float, gravity: float = 9.81) -> float:
    """sqrt(2 H / g), the free fall from the tower top used as the yardstick."""
    return float(math.sqrt(2.0 * height / gravity))


def collapse_rubble_height(height: float, compaction: float) -> float:
    """lambda H, the height of the heap once the whole tower has been compacted."""
    return float(compaction * height)


def collapse_density(depth: NDArray[np.float64] | float, base: float, slope: float,
                     height: float) -> NDArray[np.float64]:
    """mu(zeta) = base + slope zeta / H, the smeared mass per unit height."""
    d = np.asarray(depth, dtype=np.float64)
    return np.asarray(base + slope * d / height, dtype=np.float64)


def collapse_mass(depth: float, base: float, slope: float, height: float,
                  start_depth: float = 0.0, ejected: float = 0.0) -> float:
    """m(z) of Eq. 11: the mass above the front, less the fraction thrown clear.

    Below ``start_depth`` the whole mass counts; the stories crushed
    after that keep only the fraction 1 - kappa_out.
    """
    def whole(d: float) -> float:
        return base * d + slope * d * d / (2.0 * height)
    if depth <= start_depth:
        return float(whole(depth))
    return float(whole(start_depth) + (1.0 - ejected) * (whole(depth) - whole(start_depth)))


def collapse_dimensionless(force: float, density: float, compaction: float, height: float,
                           gravity: float = 9.81) -> tuple[float, float]:
    """(Q, P) of Eq. 31: Q = 1 / (1 - lambda) and P = F_c / [mu (1 - lambda) g H]."""
    q = 1.0 / (1.0 - compaction)
    p = force / (density * (1.0 - compaction) * gravity * height)
    return float(q), float(p)


def collapse_crush_down_constant(depth: float, speed: float, growth: float, resistance: float,
                                 height: float, gravity: float = 9.81) -> float:
    """The constant C of Eq. 35, conserved by the crush-down phase.

    With f = z / H, dots taken in the dimensionless time t sqrt(g / H)
    and phi = f^2 / 2, Eq. 35 reads
    phi-dot^2 = (4/3) Q sqrt(2) phi^(3/2) - 2 P phi + C.
    """
    f = depth / height
    rate = speed / math.sqrt(gravity * height)
    phi = 0.5 * f * f
    return float((f * rate) ** 2 - (4.0 / 3.0) * growth * math.sqrt(2.0) * phi**1.5
                 + 2.0 * resistance * phi)


def collapse_crush_up_constant(depth: float, speed: float, growth: float, resistance: float,
                               height: float, gravity: float = 9.81) -> float:
    """The constant C of Eq. 39, conserved by the crush-up phase.

    With the same scaling, f-dot^2 = 2 (P ln f - Q f) + C.
    """
    f = depth / height
    rate = speed / math.sqrt(gravity * height)
    return float(rate * rate - 2.0 * (resistance * math.log(f) - growth * f))


def collapse_terminal_acceleration(force: float, mass: float, compaction: float,
                                   gravity: float = 9.81) -> float:
    """[F_c / m - g] / (1 - lambda), the acceleration the crush-up front ends with.

    The mass above the front vanishes as the front reaches the top, so
    this turns positive and the front must decelerate; the source shows
    that for F_c > 0 the front can therefore never reach the top.
    """
    return float((force / mass - gravity) / (1.0 - compaction))
