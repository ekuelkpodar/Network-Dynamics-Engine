"""Closed forms for the auxin-driven polarized transport model of
H. Jonsson, M. G. Heisler, B. E. Shapiro, E. M. Meyerowitz and
E. Mjolsness, "An auxin-driven polarized transport model for
phyllotaxis", Proc. Natl. Acad. Sci. USA 103 (2006) 1633-1638.

With the linear polarization feedback and PIN1 at its equilibrium
polarization, Eq. 1 reads

    dA_i/dt = D sum_k (A_k - A_i) + T sum_k (A_k P_ki - A_i P_ik),
    P_ik = P A_k / sum_(j in N_i) A_j,

so the only parameter is the ratio D / TP.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def growth_rate(wavenumber: NDArray[np.float64] | float, ratio: float,
                level: float = 1.0) -> NDArray[np.float64]:
    """The growth rate of a small perturbation of wavenumber q on a ring
    of cells, in units of TP.

    Linearising Eq. 1 about the homogeneous fixed point A_i = A gives,
    for a perturbation proportional to exp(i q n),

        lambda(q) = A (1 - cos q) (cos q - 2 D / TP).
    """
    cosine = np.cos(np.asarray(wavenumber, dtype=np.float64))
    return np.asarray(level * (1.0 - cosine) * (cosine - 2.0 * ratio), dtype=np.float64)


def is_unstable(ratio: float) -> bool:
    """The homogeneous fixed point is unstable when D / TP < 0.5.

    Some wavenumber has a positive growth rate only when 2 D / TP is
    below one, which is the threshold the source reports.
    """
    return bool(ratio < 0.5)


def fastest_wavenumber(ratio: float) -> float:
    """The wavenumber of largest growth rate, from d lambda / d cos q = 0.

    cos q* = 1/2 + D / TP, so the wavenumber falls to zero as the ratio
    approaches the threshold.
    """
    if not is_unstable(ratio):
        raise ValueError("no mode grows at or above the threshold D / TP = 0.5")
    return float(np.arccos(0.5 + ratio))


def peak_spacing(ratio: float) -> float:
    """The spacing between peaks the fastest-growing mode sets, in
    cells: 2 pi / q*.  It grows with D / TP, as Fig. 3 shows."""
    return float(2.0 * np.pi / fastest_wavenumber(ratio))


def polarisation(auxin: NDArray[np.float64], neighbours: NDArray[np.int_],
                 total: float = 1.0) -> NDArray[np.float64]:
    """P_ik for every cell i and neighbour k, the equilibrium
    polarization P A_k / sum_j A_j of the linear feedback."""
    values = np.asarray(auxin, dtype=np.float64)[neighbours]
    sums = values.sum(axis=1, keepdims=True)
    return np.asarray(total * values / np.where(sums > 0, sums, 1.0), dtype=np.float64)
