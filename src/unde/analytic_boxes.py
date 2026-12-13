"""Results for the Lorenz-96 model (PM-275; equation numbers of Lorenz and
Emanuel 1998) and for Stommel's two-vessel model (PM-292; Stommel 1961).
:mod:`unde.analytic` re-exports the functions.
"""

from __future__ import annotations

import cmath
import math

import numpy as np
from numpy.typing import NDArray

__all__ = ["lorenz96_critical_forcing", "lorenz96_growth_rate", "lorenz96_kaplan_yorke_dimension",
           "lorenz96_lyapunov_exponents", "lorenz96_unstable_wavenumbers",
           "lorenz96_wave_velocities", "stommel_equilibria", "stommel_equilibrium_type",
           "stommel_resistance_limit"]

Arr = NDArray[np.float64]


# ---------------------------------------------------------------- PM-275
def lorenz96_growth_rate(forcing: float, k: float) -> complex:
    """Rate at which a small wave exp(ikj) on the steady state X_j = F changes
    (Eq. 6): dp_k/dt = [(e^{ik} - e^{-2ik}) F - 1] p_k.

    The real part, (cos k - cos 2k) F - 1, is the growth rate of the amplitude;
    the imaginary part, (sin k + sin 2k) F, is the rate at which the phase
    advances, so that the wave moves towards lower site numbers (westward) at
    the speed of :func:`lorenz96_wave_velocities`.  ``k`` is in radians per site.
    """
    return (cmath.exp(1j * k) - cmath.exp(-2j * k)) * forcing - 1.0


def lorenz96_wave_velocities(forcing: float, k: float) -> tuple[float, float]:
    """Phase velocity c = -(sin k + sin 2k) F / k and group velocity
    c_g = -(cos k + 2 cos 2k) F of small waves on the steady state, in sites per
    time unit, positive eastward (Sec. 2)."""
    if k == 0:
        raise ValueError("k must not be zero")
    return (-(math.sin(k) + math.sin(2 * k)) * forcing / k,
            -(math.cos(k) + 2 * math.cos(2 * k)) * forcing)


def _wave_factors(sites: int) -> list[tuple[int, float]]:
    """(m, cos k - cos 2k) for the wavenumbers m = 0 ... J/2 that fit on J sites."""
    if sites < 1:
        raise ValueError("sites must be at least 1")
    return [(m, math.cos(2 * math.pi * m / sites) - math.cos(4 * math.pi * m / sites))
            for m in range(sites // 2 + 1)]


def lorenz96_critical_forcing(sites: int | None = None) -> float:
    """Forcing above which the steady state X_j = F is unstable.

    Without ``sites``: 8/9, reached by the wave with cos k = 1/4 (4.77 sites
    long).  With ``sites``: the smallest 1 / (cos k - cos 2k) over the waves that
    fit on that many sites; for 40 sites sqrt(4/5) = 0.894, wavenumber 8.
    Infinite if no wave that fits can grow.
    """
    if sites is None:
        return 8.0 / 9.0
    best = max(factor for _, factor in _wave_factors(sites))
    return 1.0 / best if best > 1e-12 else math.inf


def lorenz96_unstable_wavenumbers(sites: int, forcing: float) -> list[int]:
    """Wavenumbers m (waves around the circle, 0 to J/2) of the small waves that
    grow on the steady state X_j = F: those with (cos k - cos 2k) F > 1,
    k = 2 pi m / J."""
    return [m for m, factor in _wave_factors(sites) if factor * forcing > 1.0]


def _tangent(x: Arr, v: Arr) -> Arr:
    """Eq. 7 for the columns of ``v``: the equation for small departures from ``x``."""
    col = x[:, None]

    def at(a: Arr, shift: int) -> Arr:  # a at site j + shift
        return np.roll(a, -shift, axis=0)

    return np.asarray(at(col, -1) * at(v, 1) - v + (at(col, 1) - at(col, -2)) * at(v, -1)
                      - at(col, -1) * at(v, -2))


def lorenz96_lyapunov_exponents(sites: int = 40, forcing: float = 8.0, duration: float = 500.0,
                                step: float = 0.05, transient: float = 50.0, seed: int = 0) -> Arr:
    """Lyapunov exponents of Eq. 1, largest first, estimated numerically.

    Eq. 1 and the equation for small departures (Eq. 7) are integrated together
    with the source's scheme, fourth-order Runge-Kutta with a step of 0.05; a full
    set of departures is kept orthogonal by a QR factorisation after every step,
    and the exponents are the average growth rates of its columns over
    ``duration`` time units after ``transient``.  The start is the source's
    random start (Sec. 4).  An estimate: its error falls as 1/sqrt(duration).
    The cost grows with sites^3 * duration / step.
    """
    from .engines.e4_boxes import lorenz96_tendency

    if sites < 4:
        raise ValueError("sites must be at least 4")
    if not (step > 0 and duration > 0 and transient >= 0):
        raise ValueError("step and duration must be positive and transient must not be negative")
    rng = np.random.default_rng(seed)
    x = rng.normal(forcing / 4.0, abs(forcing) / 2.0, sites)
    v = np.linalg.qr(rng.normal(size=(sites, sites)))[0]

    def advance(x: Arr, v: Arr) -> tuple[Arr, Arr]:
        k1, l1 = lorenz96_tendency(x, forcing), _tangent(x, v)
        x2 = x + step / 2 * k1
        k2, l2 = lorenz96_tendency(x2, forcing), _tangent(x2, v + step / 2 * l1)
        x3 = x + step / 2 * k2
        k3, l3 = lorenz96_tendency(x3, forcing), _tangent(x3, v + step / 2 * l2)
        x4 = x + step * k3
        k4, l4 = lorenz96_tendency(x4, forcing), _tangent(x4, v + step * l3)
        return (x + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4),
                v + step / 6 * (l1 + 2 * l2 + 2 * l3 + l4))

    total = np.zeros(sites)
    n_before, n = round(transient / step), max(round(duration / step), 1)
    for i in range(n_before + n):
        x, v = advance(x, v)
        v, r = np.linalg.qr(v)
        if i >= n_before:
            total += np.log(np.abs(np.diag(r)))
    return np.asarray(np.sort(total / (n * step))[::-1])


def lorenz96_kaplan_yorke_dimension(exponents: Arr) -> float:
    """Fractional dimension by the formula of Kaplan and Yorke: with the
    exponents in falling order, k + (sum of the first k) / |exponent k+1|, k being
    the largest number of exponents whose sum is not negative."""
    lam = np.sort(np.asarray(exponents, np.float64))[::-1]
    sums = np.cumsum(lam)
    if sums[0] < 0:
        return 0.0
    k = int(np.flatnonzero(sums >= 0)[-1])
    if k + 1 >= lam.size:
        return float(lam.size)
    return float(k + 1 + sums[k] / abs(lam[k + 1]))


# ---------------------------------------------------------------- PM-292
def _stommel_check(ratio: float, delta: float, lam: float) -> None:
    if not (delta > 0 and lam > 0):
        raise ValueError("delta and lambda must be positive")
    if ratio < 0:
        raise ValueError("R must not be negative")


def stommel_equilibria(ratio: float, delta: float, lam: float) -> list[tuple[float, float, float]]:
    """The steady states (f, x, y) of the two-vessel experiment, by rising flow f.

    In a steady state x = 1 / (1 + |f|/delta) and y = 1 / (1 + |f|), and the flow
    solves lambda f = -1 / (1 + |f|) + R / (1 + |f|/delta), the source's
    lambda f = phi(f; R, delta).  Cleared of fractions this is one cubic for
    f > 0 and another for f < 0; their real roots of the right sign are returned.
    """
    _stommel_check(ratio, delta, lam)
    flows: list[float] = [0.0] if ratio == 1.0 else []
    for sign in (1.0, -1.0):
        # with g = |f| > 0:  sign lam g (1 + g)(1 + g/delta) + (1 + g/delta) - R (1 + g) = 0
        a = sign * lam
        cubic = [a / delta, a * (1 + 1 / delta), a + 1 / delta - ratio, 1.0 - ratio]
        for root in np.roots(cubic):
            if abs(root.imag) <= 1e-9 * max(1.0, abs(root)) and root.real > 1e-12:
                g = float(root.real)
                for _ in range(3):  # Newton steps on the cubic
                    value = ((cubic[0] * g + cubic[1]) * g + cubic[2]) * g + cubic[3]
                    slope = (3 * cubic[0] * g + 2 * cubic[1]) * g + cubic[2]
                    if slope != 0:
                        g -= value / slope
                flows.append(sign * g)
    return [(f, 1.0 / (1.0 + abs(f) / delta), 1.0 / (1.0 + abs(f))) for f in sorted(flows)]


def stommel_equilibrium_type(ratio: float, delta: float, lam: float, flow: float) -> str:
    """Kind of the steady state with flow ``flow`` by the conditions of the
    source's appendix: 'stable node', 'unstable node', 'saddle', 'stable spiral',
    'unstable spiral' or 'centre'.

    With X, Y the steady values, the coefficients are, for f < 0 (Y > R X):
    a = R Y/lambda, b = -1 - (2Y - R X)/lambda, c = -delta + (2 R X - Y)/lambda,
    d = -X/lambda, and for f > 0 the same with lambda replaced by -lambda.  The
    kind follows from (b - c)^2 + 4ad, ad - bc and b + c.
    """
    _stommel_check(ratio, delta, lam)
    if flow == 0:
        raise ValueError("the appendix does not cover a steady state without flow")
    x, y = 1.0 / (1.0 + abs(flow) / delta), 1.0 / (1.0 + abs(flow))
    signed = lam if flow < 0 else -lam
    a = ratio * y / signed
    b = -1.0 - (2 * y - ratio * x) / signed
    c = -delta + (2 * ratio * x - y) / signed
    d = -x / signed
    disc, cross, trace = (b - c) ** 2 + 4 * a * d, a * d - b * c, b + c
    if disc >= 0:
        if cross > 0:
            return "saddle"
        return "stable node" if trace < 0 else "unstable node"
    if trace == 0:
        return "centre"
    return "stable spiral" if trace < 0 else "unstable spiral"


def stommel_resistance_limit(ratio: float, delta: float) -> float:
    """Largest lambda with three steady states, for R > 1 and R delta < 1: the
    slope of the steepest straight line through the origin that still touches
    phi(f; R, delta) where f is negative (the construction of the source's
    Fig. 6; the number itself is this library's calculation).  Above it only
    the salinity-driven steady state is left.  0 if there is no such lambda.
    """
    if not (delta > 0 and ratio >= 0):
        raise ValueError("delta must be positive and R must not be negative")
    if not (ratio > 1 and ratio * delta < 1):
        return 0.0

    def slope(g: float) -> float:  # phi(-g) / (-g)
        return (1.0 / (1.0 + g) - ratio / (1.0 + g / delta)) / g

    # phi(-g) is negative for g above this zero; the slope is positive only there
    zero = (ratio - 1.0) * delta / (1.0 - ratio * delta)
    lo, hi = zero, zero + 1.0
    while slope(hi * 2) > slope(hi):
        hi *= 2
    hi *= 2
    ratio_golden = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(200):  # golden-section search for the single maximum
        m1, m2 = hi - ratio_golden * (hi - lo), lo + ratio_golden * (hi - lo)
        if slope(m1) < slope(m2):
            lo = m1
        else:
            hi = m2
    return slope((lo + hi) / 2)
