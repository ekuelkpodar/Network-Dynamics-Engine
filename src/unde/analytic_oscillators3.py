"""Results for the population of limit-cycle oscillators with all-to-all
coupling (PM-061), from Matthews, Mirollo and Strogatz, 'Dynamics of a large
system of coupled nonlinear oscillators', Physica D 52, 293-331 (1991).  Each
function names the equation of that paper it comes from.
:mod:`unde.analytic` re-exports them.

The width of a frequency distribution g is measured as the paper does, by
Delta = 1 / (pi g(0)).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.special import erfcx, erfinv

__all__ = ["STUART_LANDAU_DISTRIBUTIONS", "stuart_landau_death_width", "stuart_landau_frequencies",
           "stuart_landau_incoherence_width", "stuart_landau_kernel_integral",
           "stuart_landau_locked_state", "stuart_landau_locking_width"]

#: the four frequency distributions of the paper's Table 1
STUART_LANDAU_DISTRIBUTIONS = ("uniform", "triangle", "gaussian", "lorentzian")


def _known(frequencies: str) -> None:
    if frequencies not in STUART_LANDAU_DISTRIBUTIONS:
        raise ValueError(f"frequencies must be one of {', '.join(STUART_LANDAU_DISTRIBUTIONS)}")


def stuart_landau_frequencies(frequencies: str, n: int, width: float) -> NDArray[np.float64]:
    """The natural frequencies omega_1 <= ... <= omega_n of the paper's Table 1.

    They are not drawn at random but placed at fixed quantiles of the
    distribution, with mean zero:

    * uniform on |omega| <= pi Delta / 2:  [(2j - n - 1)/(n - 1)] pi Delta / 2;
    * triangle on |omega| <= pi Delta:  [sqrt(2(j - 1)/(n - 1)) - 1] pi Delta for
      j < (n + 1)/2 and [1 - sqrt(2(n - j)/(n - 1))] pi Delta for j > (n + 1)/2
      (0 for the middle oscillator of an odd number);
    * Gaussian, g = exp(-omega^2 / (pi Delta^2)) / (pi Delta):
      sqrt(pi) Delta erfinv[(2j - n - 1)/(n + 1)];
    * Lorentzian, g = Delta / (pi (omega^2 + Delta^2)):
      Delta tan[(pi/2)(2j - n - 1)/(n + 1)].
    """
    _known(frequencies)
    if n < 2:
        raise ValueError("at least two oscillators are needed")
    if width < 0:
        raise ValueError("the width must not be negative")
    j = np.arange(1, n + 1, dtype=np.float64)
    if frequencies == "uniform":
        return np.asarray((2 * j - n - 1) / (n - 1) * (math.pi * width / 2))
    if frequencies == "triangle":
        low = (np.sqrt(2 * np.minimum(j - 1, n - 1) / (n - 1)) - 1) * math.pi * width
        high = (1 - np.sqrt(2 * np.minimum(n - j, n - 1) / (n - 1))) * math.pi * width
        return np.asarray(np.where(2 * j < n + 1, low, np.where(2 * j > n + 1, high, 0.0)))
    u = (2 * j - n - 1) / (n + 1)
    if frequencies == "gaussian":
        return np.asarray(math.sqrt(math.pi) * width * erfinv(u))
    return np.asarray(width * np.tan(math.pi / 2 * u))


def stuart_landau_kernel_integral(a: float, frequencies: str, width: float) -> float:
    """I(a) = integral of a / (a^2 + omega^2) g(omega) d omega for a > 0, the
    function of the paper's appendix (Eq. A.1), in closed form for the four
    distributions of Table 1.  It tends to pi g(0) = 1/Delta as a -> 0+
    (Eqs. 5.2 and A.2) and to 1/a for large a."""
    _known(frequencies)
    if a <= 0 or width <= 0:
        raise ValueError("a and the width must be positive")
    if frequencies == "uniform":
        return 2.0 / (math.pi * width) * math.atan(math.pi * width / (2 * a))
    if frequencies == "triangle":
        c = math.pi * width
        return 2.0 / (c * c) * (c * math.atan(c / a) - 0.5 * a * math.log1p((c / a) ** 2))
    if frequencies == "gaussian":
        return float(erfcx(a / (math.sqrt(math.pi) * width))) / width
    return 1.0 / (a + width)


def stuart_landau_death_width(coupling: float, frequencies: str) -> float:
    """The width Delta above which amplitude death (every oscillator at rest at
    the origin) is linearly stable for infinitely many oscillators, for a
    coupling K > 1: the root of I(K - 1) = 1/K (Eq. 5.1).  For K <= 1 death is
    never stable and the function raises.  The curve ends at the corner
    K = 1, Delta = 1 for every distribution; for the Lorentzian it is Delta = 1
    for every K."""
    if coupling <= 1:
        raise ValueError("amplitude death is stable only for a coupling above 1")
    target = 1.0 / coupling
    return float(brentq(lambda d: stuart_landau_kernel_integral(coupling - 1.0, frequencies, d) - target,
                        1e-9, 1e9, xtol=1e-14, rtol=1e-14))


def stuart_landau_incoherence_width(coupling: float, frequencies: str) -> float:
    """The width Delta above which the incoherent state (every oscillator
    turning at its own frequency on the circle of radius sqrt(1 - K), order
    parameter zero) is stable for infinitely many oscillators, for 0 < K < 1:
    the root of 2/K = 1/Delta + I(2(1 - K)) (Eq. 6.1.14).  For small K it is
    K/2, the threshold of the phase model; it reaches Delta = 1 at K = 1."""
    if not 0 < coupling < 1:
        raise ValueError("the incoherent state exists for a coupling between 0 and 1")
    a = 2.0 * (1.0 - coupling)
    return float(brentq(lambda d: 1.0 / d + stuart_landau_kernel_integral(a, frequencies, d) - 2.0 / coupling,
                        1e-9, 1e9, xtol=1e-14, rtol=1e-14))


def stuart_landau_locking_width(coupling: float, frequencies: str) -> float:
    """The width Delta below which the frequency-locked state is stable, as the
    paper's power series for small coupling K: for the uniform distribution
    K/2 + K^2/12 + (7/72 - pi/128) K^3 (Eq. 7.7.6), for the triangle
    distribution (3 pi - 4)/(6 pi) (K + K^2/3) (Eq. 7.7.7).  The paper gives no
    such series for the other two distributions, which have no stable locked
    state for K < 1 (Sec. 7.2)."""
    if coupling < 0:
        raise ValueError("the coupling must not be negative")
    if frequencies == "uniform":
        return coupling / 2 + coupling ** 2 / 12 + (7 / 72 - math.pi / 128) * coupling ** 3
    if frequencies == "triangle":
        return (3 * math.pi - 4) / (6 * math.pi) * (coupling + coupling ** 2 / 3)
    raise ValueError("the paper gives a locking boundary for the uniform and triangle distributions only")


def _largest_roots(omega: NDArray[np.float64], coupling: float, r_order: float) -> NDArray[np.float64]:
    """For every frequency the largest real root s = r^2 of the cubic of Eq. 7.1.5,
    s [(s + K - 1)^2 + omega^2] = K^2 R^2."""
    n = omega.size
    c2, c1, c0 = 2.0 * (coupling - 1.0), (coupling - 1.0) ** 2 + omega ** 2, -(coupling * r_order) ** 2
    companion = np.zeros((n, 3, 3))
    companion[:, 1, 0] = companion[:, 2, 1] = 1.0
    companion[:, 0, 2], companion[:, 1, 2], companion[:, 2, 2] = -c0, -c1, -c2
    roots = np.linalg.eigvals(companion)
    real = np.where(np.abs(roots.imag) <= 1e-7 * np.maximum(1.0, np.abs(roots)), roots.real, -np.inf)
    s = real.max(axis=1)
    for _ in range(3):  # polish with Newton's method
        slope = 3 * s * s + 2 * c2 * s + c1
        s = s - np.where(slope != 0, (s ** 3 + c2 * s * s + c1 * s + c0) / np.where(slope != 0, slope, 1.0), 0.0)
    return np.asarray(s)


def stuart_landau_locked_state(omega: NDArray[np.float64],
                               coupling: float) -> tuple[float, NDArray[np.complex128]] | None:
    """The frequency-locked state of oscillators with natural frequencies
    ``omega`` (of zero mean): the order parameter R and the positions z_j, with
    the centroid on the positive real axis.  ``None`` when there is none.

    In a locked state every oscillator is at rest (in the frame turning at the
    mean frequency): K R sin(theta) = omega r and K R cos(theta) = r (K - 1 + r^2)
    (Eqs. 7.1.1-7.1.2), so r^2 solves the cubic of Eq. 7.1.5.  Of its roots the
    largest is taken for every oscillator, which the paper shows to be the only
    choice that can be stable (Sec. 7.6), and R is the largest value consistent
    with K R^2 = mean of r^2 (r^2 + K - 1) (Eq. 7.1.9 as a sum over the
    oscillators).  Whether that state is stable is not examined here.
    """
    omega = np.asarray(omega, np.float64)
    if coupling <= 0 or omega.size < 2:
        return None

    def gap(r_order: float) -> float:
        s = _largest_roots(omega, coupling, r_order)
        return float((s * (s + coupling - 1.0)).mean() - coupling * r_order * r_order)

    grid = np.linspace(1.0, 1e-3, 400)
    values = [gap(float(r)) for r in grid]
    for hi, lo, f_hi, f_lo in zip(grid[:-1], grid[1:], values[:-1], values[1:], strict=True):
        if f_hi == 0.0 or f_hi * f_lo < 0:
            r_order = float(hi) if f_hi == 0.0 else float(brentq(gap, lo, hi, xtol=1e-15, rtol=1e-15))
            if abs(gap(r_order)) > 1e-9:  # a jump of the largest root, not a solution
                return None
            s = _largest_roots(omega, coupling, r_order)
            r = np.sqrt(np.maximum(s, 0.0))
            z = r * (r * (coupling - 1.0 + s) + 1j * omega * r) / (coupling * r_order)
            return r_order, np.asarray(z, np.complex128)
    return None
