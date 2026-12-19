"""Closed-form results for the inertial spin model of PM-544 (A. Cavagna
et al., "Flocking and turning: a new model for self-organized collective
motion", J. Stat. Phys. 158 (2015) 601-627).

The spin-wave analysis of Section IV: the speed of the turning waves in
the deterministic limit (Eq. 50), the dispersion law with dissipation
(Eqs. 49 and 51-52), its overdamped Vicsek limit, and the condition of
Eq. 53 for a finite flock to carry a turn from end to end.
"""

from __future__ import annotations

import cmath
import math

__all__ = [
    "inertial_spin_dispersion",
    "inertial_spin_modes",
    "inertial_spin_overdamped_mode",
    "inertial_spin_scales",
    "inertial_spin_speed",
    "inertial_spin_underdamped_eta",
]


def inertial_spin_speed(alignment: float, inertia: float, neighbours: float, spacing: float) -> float:
    """Speed of the turning waves, Eq. 50: c_s = sqrt(J n_c a^2 / chi)."""
    if inertia <= 0:
        raise ValueError("the generalised inertia must be positive")
    if alignment < 0 or neighbours < 0 or spacing < 0:
        raise ValueError("alignment, number of neighbours and spacing must not be negative")
    return math.sqrt(alignment * neighbours / inertia) * spacing


def inertial_spin_dispersion(omega: complex, wavenumber: float, alignment: float, inertia: float,
                             friction: float, neighbours: float, spacing: float) -> complex:
    """Left-hand side of the dispersion law of Eq. 49, whose roots are the modes."""
    speed = inertial_spin_speed(alignment, inertia, neighbours, spacing)
    return inertia * omega**2 - 1j * friction * omega - inertia * speed**2 * wavenumber**2


def inertial_spin_scales(alignment: float, inertia: float, friction: float, neighbours: float,
                         spacing: float, wavenumber: float) -> tuple[float, float, float]:
    """The three scales of Eq. 52: the zero-dissipation frequency omega_0 at
    this wave number, the wave number k_0 below which waves are evanescent,
    and the decay time tau = 2 chi / eta."""
    speed = inertial_spin_speed(alignment, inertia, neighbours, spacing)
    if friction < 0:
        raise ValueError("the friction must not be negative")
    k0 = friction / (2 * math.sqrt(alignment * neighbours * inertia) * spacing) if speed else math.inf
    tau = 2 * inertia / friction if friction else math.inf
    return speed * wavenumber, k0, tau


def inertial_spin_modes(wavenumber: float, alignment: float, inertia: float, friction: float,
                        neighbours: float, spacing: float) -> tuple[complex, complex]:
    """The two modes of Eq. 51, omega = i / tau +/- omega_0 sqrt(1 - k_0^2 / k^2).

    For ``k > k0`` the modes propagate and decay; below it they are purely
    imaginary, so a disturbance dies where it is.
    """
    omega0, k0, tau = inertial_spin_scales(alignment, inertia, friction, neighbours, spacing, wavenumber)
    if wavenumber <= 0:
        raise ValueError("the wave number must be positive")
    root = cmath.sqrt(1 - (k0 / wavenumber) ** 2)
    offset = 1j / tau if math.isfinite(tau) else 0j
    return (offset + omega0 * root, offset - omega0 * root)


def inertial_spin_overdamped_mode(wavenumber: float, alignment: float, friction: float,
                                  neighbours: float, spacing: float) -> complex:
    """The Vicsek limit chi / eta^2 -> 0 of Section IV C: the purely
    diffusive mode omega = i (J n_c a^2 / eta) k^2, which does not travel."""
    if friction <= 0:
        raise ValueError("the overdamped limit needs a positive friction")
    return 1j * alignment * neighbours * spacing**2 / friction * wavenumber**2


def inertial_spin_underdamped_eta(alignment: float, inertia: float, neighbours: float, spacing: float,
                                  size: float) -> float:
    """Largest friction that still carries a turn across a flock of linear
    size ``size``, Eq. 53: eta < sqrt(J n_c chi) a / L."""
    if size <= 0:
        raise ValueError("the size of the flock must be positive")
    return math.sqrt(alignment * neighbours * inertia) * spacing / size
