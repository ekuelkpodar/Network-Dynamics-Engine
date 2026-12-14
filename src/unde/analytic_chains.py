"""Closed forms and static states of the Frenkel-Kontorova model (PM-171).
Equation numbers are those of Braun and Kivshar, Physics Reports 306, 1-108
(1998), in the dimensionless units of their Eq. 2.11: atoms of unit mass, a
substrate potential 1 - cos x of period a_s = 2 pi, springs of constant g.
:mod:`unde.analytic` re-exports the functions.

The closed forms are the source's.  :func:`fk_static_kink` is a numerical
solution of the source's Eq. 2.58 (the stationary states of the chain with one
kink), from which :func:`fk_kink_energy`, :func:`fk_pn_barrier` and
:func:`fk_pn_frequency` take the exact values that the closed forms
approximate.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh_tridiagonal, solve_banded

__all__ = ["FkStaticKink", "fk_kink_energy", "fk_kink_energy_weak_coupling", "fk_phonon_frequency",
           "fk_pn_barrier", "fk_pn_barrier_bare", "fk_pn_barrier_strong_coupling",
           "fk_pn_barrier_weak_coupling", "fk_pn_frequency", "fk_pn_frequency_bare",
           "fk_sg_breather_energy", "fk_sg_kink_energy", "fk_sg_kink_mass", "fk_static_kink"]

#: the numerical prefactor of Eq. 2.62 as the source prints it
LAZUTKIN_PREFACTOR = 712.26784
#: above this spring constant the barrier (below 1e-9 of the kink's energy) is
#: lost in the rounding of the two energies whose difference it is
_BARRIER_LIMIT = 9.0
#: largest spring constant for which the static kink is computed (the chain
#: needed grows as its square root)
_STATIC_LIMIT = 1.0e4


def _positive(coupling: float) -> float:
    g = float(coupling)
    if not g > 0.0:
        raise ValueError("the spring constant g must be positive")
    return g


def fk_phonon_frequency(coupling: float, wavenumber: float) -> float:
    """Frequency of a small-amplitude wave u_n ~ exp(i omega t - i kappa n):
    omega^2 = 1 + 2 g (1 - cos kappa), Eq. 2.17.  The band runs from 1
    (Eq. 2.18) to sqrt(1 + 4 g) at kappa = pi (Eq. 2.19)."""
    return math.sqrt(1.0 + 2.0 * _positive(coupling) * (1.0 - math.cos(wavenumber)))


def fk_sg_kink_energy(coupling: float) -> float:
    """Rest energy of the sine-Gordon kink, 8 sqrt(g) (Eq. 2.34): the limit of
    the kink's energy in the chain for g much larger than 1."""
    return 8.0 * math.sqrt(_positive(coupling))


def fk_sg_kink_mass(coupling: float) -> float:
    """Rest mass of the sine-Gordon kink, 2 / (pi^2 sqrt(g)) (Eq. 2.33), for a
    kink coordinate measured in the units in which the lattice spacing is 2 pi."""
    return 2.0 / (math.pi ** 2 * math.sqrt(_positive(coupling)))


def fk_sg_breather_energy(coupling: float, frequency: float) -> float:
    """Energy of the sine-Gordon breather of internal frequency Omega,
    2 eps_k sqrt(1 - Omega^2) with eps_k = 8 sqrt(g) (Eq. 2.38)."""
    if not 0.0 < frequency < 1.0:
        raise ValueError("the breather's frequency must be above 0 and below 1")
    return 2.0 * fk_sg_kink_energy(coupling) * math.sqrt(1.0 - frequency * frequency)


def fk_pn_barrier_bare(coupling: float) -> float:
    """The 'bare' Peierls-Nabarro barrier of Eq. 2.50, obtained with the
    sine-Gordon kink shape, for g much larger than 1:
    32 pi^2 g / sinh(pi^2 sqrt(g)) (1 + 1 / (2 pi^2 g))."""
    g = _positive(coupling)
    x = math.pi ** 2 * math.sqrt(g)
    # 1 / sinh(x) without overflow for large x
    inverse_sinh = 2.0 * math.exp(-x) / (1.0 - math.exp(-2.0 * x))
    return 32.0 * math.pi ** 2 * g * inverse_sinh * (1.0 + 1.0 / (2.0 * math.pi ** 2 * g))


def fk_pn_barrier_strong_coupling(coupling: float) -> float:
    """The Peierls-Nabarro barrier in the limit of large g, Eq. 2.62 (the
    result of Lazutkin et al. quoted by the source): A g exp(-pi^2 sqrt(g))
    with A = 712.26784."""
    g = _positive(coupling)
    return LAZUTKIN_PREFACTOR * g * math.exp(-math.pi ** 2 * math.sqrt(g))


def fk_pn_barrier_weak_coupling(coupling: float) -> float:
    """The Peierls-Nabarro barrier for g much smaller than 1 in the lowest
    approximation, 2 - pi^2 g (Eq. 2.65)."""
    return 2.0 - math.pi ** 2 * _positive(coupling)


def fk_kink_energy_weak_coupling(coupling: float) -> float:
    """The kink's rest energy for g much smaller than 1 in the lowest
    approximation, 2 pi^2 g (1 - 2 g) (Eq. 2.64)."""
    g = _positive(coupling)
    return 2.0 * math.pi ** 2 * g * (1.0 - 2.0 * g)


def fk_pn_frequency_bare(coupling: float) -> float:
    """Frequency of small oscillations of a kink at the bottom of the
    Peierls-Nabarro potential from Eq. 2.74, omega^2 = E_PN / (2 m), with the
    bare barrier of Eq. 2.50 and the sine-Gordon mass of Eq. 2.33 (for g much
    larger than 1).  The source's Eq. 2.79 prints this combination with the
    prefactor 2 pi^6 / 3 where Eqs. 2.74, 2.50 and 2.33 give 8 pi^4."""
    return math.sqrt(fk_pn_barrier_bare(coupling) / (2.0 * fk_sg_kink_mass(coupling)))


class FkStaticKink(NamedTuple):
    """A stationary state of the chain with one kink (see :func:`fk_static_kink`)."""

    #: potential energy above that of the chain without a kink
    energy: float
    #: displacements u_n of the atoms, falling from 2 pi to 0
    displacements: NDArray[np.float64]
    #: smallest eigenvalue of the matrix of second derivatives of the energy:
    #: the squared frequency of the slowest small oscillation (negative at the saddle)
    lowest_squared_frequency: float


def fk_static_kink(coupling: float, saddle: bool = False) -> FkStaticKink:
    """The stationary state with one kink: the solution of
    g (u_(n+1) + u_(n-1) - 2 u_n) - sin u_n = 0 (Eq. 2.58) that goes from 2 pi
    far to the left to 0 far to the right.

    There are two (the source's Fig. 2): the state of lowest energy, with the
    kink's centre midway between two atoms, and, with ``saddle``, the one with
    an atom on top of the substrate potential, which is a saddle point of the
    energy.  The chain is long enough for the ends to be at the bottom of
    their wells to rounding (40 kink widths to either side); the equations are
    solved by Newton's method from the sine-Gordon shape.
    """
    g = _positive(coupling)
    if g > _STATIC_LIMIT:
        raise ValueError(f"the static kink is computed for g up to {_STATIC_LIMIT:g}")
    width = math.sqrt(g)
    half = math.ceil(40.0 * width) + 20
    # Both states are symmetric about the kink's centre, u(centre + s) + u(centre - s) = 2 pi.
    # Only the atoms to the right of the centre are unknowns; the atom to the left of the
    # first of them is its mirror image (lowest state) or the atom on top, at pi (saddle).
    # This also removes the nearly free shift of the kink along the chain.
    first = 1.0 if saddle else 0.5
    u = 4.0 * np.arctan(np.exp(-np.clip((np.arange(half) + first) / width, 0.0, 700.0)))

    def residual(x: NDArray[np.float64]) -> NDArray[np.float64]:
        left = math.pi if saddle else 2.0 * math.pi - x[0]
        padded = np.concatenate([[left], x, [0.0]])
        return np.asarray(g * (padded[2:] + padded[:-2] - 2.0 * x) - np.sin(x), np.float64)

    band = np.empty((3, half))
    band[0], band[2] = g, g
    res = residual(u)
    for _ in range(200):
        band[1] = -2.0 * g - np.cos(u)
        if not saddle:
            band[1, 0] -= g
        step = solve_banded((1, 1), band, -res)
        # halve the step until the residual does not grow (Newton from a good start: rarely needed)
        size, scale = float(np.abs(res).max()), 1.0
        while True:
            trial = u + scale * step
            trial_res = residual(trial)
            if float(np.abs(trial_res).max()) <= size or scale < 1e-6:
                break
            scale *= 0.5
        u, res = trial, trial_res
        if float(np.abs(scale * step).max()) < 1e-13:
            break
    else:
        raise RuntimeError("the static kink did not converge")
    mirror = 2.0 * math.pi - u[::-1]
    u = np.concatenate([mirror, [math.pi], u]) if saddle else np.concatenate([mirror, u])
    n = u.size
    padded = np.concatenate([[2.0 * math.pi], u, [0.0]])
    energy = float(np.sum(1.0 - np.cos(u))) + 0.5 * g * float(np.sum(np.diff(padded) ** 2))
    lowest = eigh_tridiagonal(2.0 * g + np.cos(u), np.full(n - 1, -g), select="i", select_range=(0, 0),
                              eigvals_only=True)
    return FkStaticKink(energy, u, float(lowest[0]))


def fk_kink_energy(coupling: float) -> float:
    """Rest energy of the kink in the discrete chain: the energy of the
    stationary state of lowest energy with one kink (numerical, from
    :func:`fk_static_kink`).  The source's Fig. 4 shows it; Eqs. 2.34 and 2.64
    are its limits for large and small g."""
    return fk_static_kink(coupling).energy


def fk_pn_barrier(coupling: float) -> float:
    """Height of the Peierls-Nabarro barrier: the energy of the saddle state
    minus that of the lowest state with one kink (Sec. 2.3; numerical, from
    :func:`fk_static_kink`).  Computed in double precision as the difference
    of two energies, so only for g up to 9, where the barrier is still about
    1e-9 of the kink's energy; beyond that use
    :func:`fk_pn_barrier_strong_coupling`."""
    if float(coupling) > _BARRIER_LIMIT:
        raise ValueError(f"the barrier is computed numerically for g up to {_BARRIER_LIMIT:g}; "
                         "above that it is lost in rounding (use fk_pn_barrier_strong_coupling)")
    return fk_static_kink(coupling, saddle=True).energy - fk_static_kink(coupling).energy


def fk_pn_frequency(coupling: float) -> float:
    """Frequency of small oscillations of a kink trapped at the bottom of the
    Peierls-Nabarro potential (Sec. 2.4.3): the square root of the smallest
    eigenvalue of the matrix of second derivatives of the energy at the
    stationary state of lowest energy (numerical, from :func:`fk_static_kink`)."""
    return math.sqrt(max(fk_static_kink(coupling).lowest_squared_frequency, 0.0))
