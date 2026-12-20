"""Closed forms for the turbulence shell model of PM-368 (K. Ohkitani
and M. Yamada, 'Temporal intermittency in the energy cascade process
and local Lyapunov analysis in fully-developed model turbulence',
Progress of Theoretical Physics 81 (1989) 329-341).

Wavenumber space is cut into shells k_n = k_0 q^n carrying one complex
amplitude each, and

    (d/dt + nu k_n^2) u_n = i [ c_n1 u*_(n+1) u*_(n+2)
                              + c_n2 u*_(n-1) u*_(n+1)
                              + c_n3 u*_(n-1) u*_(n-2) ] + f delta_(n,4)

with c_n1 = k_n, c_n2 = -beta k_(n-1), c_n3 = (beta - 1) k_(n-2)
(Eqs. 2.1-2.2).  Those coefficients make the nonlinear term conserve
the energy sum |u_n|^2 / 2 exactly, triad by triad, and for beta > 1
they conserve a second sum k_n^alpha |u_n|^2 as well, with
beta = 1 + q^(-alpha).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


def shell_wavenumbers(count: int, ratio: float = 2.0, base: float = 2.0**-4
                      ) -> NDArray[np.float64]:
    """k_n = k_0 q^n for n = 1 .. count."""
    return np.asarray(base * ratio ** np.arange(1, count + 1), dtype=np.float64)


def shell_coefficients(wavenumbers: NDArray[np.float64], coupling: float = 0.5
                       ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """The three real constants of Eq. 2.2, with the boundary ones set to zero.

    The source zeroes c_1^(2), c_1^(3), c_2^(3), c_(N-1)^(1), c_N^(1)
    and c_N^(2), which is what closes the chain at both ends.
    """
    count = len(wavenumbers)
    first = wavenumbers.astype(np.float64).copy()
    second = np.zeros(count, dtype=np.float64)
    third = np.zeros(count, dtype=np.float64)
    second[1:] = -coupling * wavenumbers[:-1]
    third[2:] = (coupling - 1.0) * wavenumbers[:-2]
    first[count - 2:] = 0.0
    second[count - 1] = 0.0
    return first, second, third


def shell_nonlinear(amplitudes: NDArray[np.complex128], wavenumbers: NDArray[np.float64],
                    coupling: float = 0.5) -> NDArray[np.complex128]:
    """The nonlinear term of Eq. 2.1, the bracket times i."""
    first, second, third = shell_coefficients(wavenumbers, coupling)
    up1 = np.concatenate((amplitudes[1:], [0.0]))
    up2 = np.concatenate((amplitudes[2:], [0.0, 0.0]))
    down1 = np.concatenate(([0.0], amplitudes[:-1]))
    down2 = np.concatenate(([0.0, 0.0], amplitudes[:-2]))
    return np.asarray(1j * (first * np.conj(up1) * np.conj(up2)
                            + second * np.conj(down1) * np.conj(up1)
                            + third * np.conj(down1) * np.conj(down2)),
                      dtype=np.complex128)


def shell_energy(amplitudes: NDArray[np.complex128]) -> float:
    """E = sum |u_n|^2 / 2."""
    return float(np.sum(np.abs(amplitudes) ** 2) / 2.0)


def shell_enstrophy(amplitudes: NDArray[np.complex128], wavenumbers: NDArray[np.float64]
                    ) -> float:
    """Q = sum k_n^2 |u_n|^2 / 2, whose decay gives the dissipation rate 2 nu Q."""
    return float(np.sum(wavenumbers**2 * np.abs(amplitudes) ** 2) / 2.0)


def shell_spectrum(amplitudes: NDArray[np.complex128], wavenumbers: NDArray[np.float64]
                   ) -> NDArray[np.float64]:
    """E(k_n) = |u_n|^2 / (2 k_n), the energy spectrum of the model."""
    return np.asarray(np.abs(amplitudes) ** 2 / (2.0 * wavenumbers), dtype=np.float64)


def shell_transfer(amplitudes: NDArray[np.complex128], wavenumbers: NDArray[np.float64],
                   coupling: float = 0.5) -> NDArray[np.float64]:
    """The energy each shell takes from the nonlinear term, Re(u*_n N_n).

    Its sum over all shells is zero, which is the detailed conservation
    of energy that Eq. 2.2 was chosen to give.
    """
    nonlinear = shell_nonlinear(amplitudes, wavenumbers, coupling)
    return np.asarray(np.real(np.conj(amplitudes) * nonlinear), dtype=np.float64)


def shell_flux(amplitudes: NDArray[np.complex128], wavenumbers: NDArray[np.float64],
               coupling: float = 0.5) -> NDArray[np.float64]:
    """Pi(k_n), the energy crossing k_n: the transfer summed over shells n and above."""
    transfer = shell_transfer(amplitudes, wavenumbers, coupling)
    return np.asarray(np.cumsum(transfer[::-1])[::-1], dtype=np.float64)


def shell_second_invariant_exponent(coupling: float, ratio: float = 2.0) -> float:
    """alpha from beta = 1 + q^(-alpha): the exponent of the second conserved sum.

    It exists only for beta > 1; the source takes beta = 1/2 precisely
    so that energy is the only constraint.
    """
    if coupling <= 1.0:
        return float("nan")
    return float(-math.log(coupling - 1.0) / math.log(ratio))


def shell_generalised_invariant(amplitudes: NDArray[np.complex128],
                                wavenumbers: NDArray[np.float64], exponent: float) -> float:
    """sum k_n^alpha |u_n|^2, the second quantity conserved when beta = 1 + q^(-alpha)."""
    return float(np.sum(wavenumbers**exponent * np.abs(amplitudes) ** 2))


def shell_dissipation_wavenumber(dissipation: float, viscosity: float) -> float:
    """k_d = epsilon^(1/4) nu^(-3/4), the scale where viscosity takes over (Eq. 2.3)."""
    return float(dissipation**0.25 * viscosity**-0.75)


def shell_kolmogorov_spectrum(wavenumbers: NDArray[np.float64], dissipation: float,
                              constant: float = 1.0) -> NDArray[np.float64]:
    """E(k) = C epsilon^(2/3) k^(-5/3) of Eq. 2.4, the inertial-range law."""
    return np.asarray(constant * dissipation ** (2.0 / 3.0) * wavenumbers ** (-5.0 / 3.0),
                      dtype=np.float64)
