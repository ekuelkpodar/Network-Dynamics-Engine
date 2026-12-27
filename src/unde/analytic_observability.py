"""Results for network observability transitions (PM-549).

Y. Yang, J. Wang and A. E. Motter, 'Network observability transitions',
Phys. Rev. Lett. 109 (2012) 258701 (arXiv:1301.5916, with its
supplement).  A node hosting a measurement unit (chance ``phi``) is
directly observable and makes all its neighbours indirectly observable;
the largest observable component (LOC) is the largest connected set of
observable nodes.  Degree distributions are given as arrays ``pk`` with
``pk[k]`` the share of nodes of degree k.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "gamma_degrees",
    "observability_bounds",
    "observability_loc",
    "observability_moments",
    "observability_threshold",
    "poisson_degrees",
    "power_law_degrees",
]


def _pk(pk: Sequence[float] | NDArray[np.float64]) -> NDArray[np.float64]:
    arr = np.asarray(pk, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2 or np.any(arr < 0) or arr.sum() <= 0:
        raise ValueError("pk must be a non-negative array over degrees 0, 1, 2, ...")
    arr = arr / arr.sum()
    last = int(np.flatnonzero(arr > 1e-16)[-1])     # drop a negligible tail: faster sums
    return arr[: max(last + 1, 2)]


def poisson_degrees(mean: float, kmax: int = 200) -> NDArray[np.float64]:
    """Poisson degree distribution (Erdos-Renyi) of the given mean."""
    k = np.arange(kmax + 1)
    logp = k * math.log(mean) - mean - np.array([math.lgamma(x + 1) for x in k])
    return _pk(np.exp(logp))


def gamma_degrees(mean: float, variance: float, kmax: int = 200) -> NDArray[np.float64]:
    """A Gamma density of the given mean and variance evaluated at k = 1, 2, ... and
    normalised (no isolated nodes), the kind of distribution of the source's Fig. 2b.
    Its moments are close to, not exactly, the ones asked for; see
    :func:`observability_moments`."""
    shape, scale = mean ** 2 / variance, variance / mean
    k = np.arange(kmax + 1, dtype=np.float64)
    out = np.zeros(kmax + 1)
    out[1:] = np.exp((shape - 1.0) * np.log(k[1:]) - k[1:] / scale)
    return _pk(out)


def power_law_degrees(exponent: float, kmin: int, kmax: int) -> NDArray[np.float64]:
    """P(k) proportional to k^-exponent for kmin <= k <= kmax (supplement)."""
    k = np.arange(kmax + 1, dtype=np.float64)
    out = np.where(k >= kmin, np.maximum(k, 1.0) ** -exponent, 0.0)
    return _pk(out)


def observability_moments(pk: Sequence[float] | NDArray[np.float64]) -> dict[str, float]:
    """<k>, variance, <k^3> / <k> and c = G1'(1) = (<k^2> - <k>) / <k>."""
    p = _pk(pk)
    k = np.arange(p.size, dtype=np.float64)
    m1, m2, m3 = float(p @ k), float(p @ k ** 2), float(p @ k ** 3)
    return {"mean": m1, "variance": m2 - m1 ** 2, "k3_over_k": m3 / m1, "c": (m2 - m1) / m1}


def _gfs(p: NDArray[np.float64]) -> tuple[Callable[[float], float], Callable[[float], float]]:
    k = np.arange(p.size, dtype=np.float64)
    q = (k[1:] * p[1:]) / float(k @ p)          # q[l] for l = 0, 1, ...: excess degree

    p_rev, q_rev = p[::-1].tolist(), q[::-1].tolist()

    def horner(coef: list[float], x: float) -> float:
        out = 0.0
        for a in coef:
            out = out * x + a
        return out

    def g0(x: float) -> float:
        return horner(p_rev, x)

    def g1(x: float) -> float:
        return horner(q_rev, x)

    return g0, g1


def observability_loc(pk: Sequence[float] | NDArray[np.float64], phi: float,
                      tol: float = 1e-13, max_iter: int = 200_000) -> float:
    """Normalised size S of the largest observable component, Eq. 3, with s and u
    the smallest solution of Eqs. 1-2 (iterated from s = u = 0)."""
    if not 0.0 <= phi <= 1.0:
        raise ValueError("phi must lie in [0, 1]")
    p = _pk(pk)
    g0, g1 = _gfs(p)
    s = u = 0.0
    for _ in range(max_iter):
        psi = phi * g1(u) + (1.0 - phi) * s
        s_new = g1(1.0 - phi) + g1(psi) - g1((1.0 - phi) * s)
        u_new = phi * g1(u) + (1.0 - phi) * g1(psi)
        if abs(s_new - s) < tol and abs(u_new - u) < tol:
            s, u = s_new, u_new
            break
        s, u = s_new, u_new
    psi = phi * g1(u) + (1.0 - phi) * s
    size = 1.0 - phi * g0(u) - (1.0 - phi) * (g0(psi) + g0(1.0 - phi) - g0((1.0 - phi) * s))
    return max(size, 0.0)


def observability_threshold(pk: Sequence[float] | NDArray[np.float64]) -> float:
    """The threshold phi_c of Eq. 4: the smallest phi at which
    (1 - phi) G1'(1 - phi) [1 - phi G1'(1) - phi (1 - phi) G1'(1)^2] / (G1'(1) - 1) = 1.
    Zero if c = G1'(1) is infinite; one if there is no giant component (c <= 1)."""
    p = _pk(pk)
    k = np.arange(p.size, dtype=np.float64)
    q = (k[1:] * p[1:]) / float(k @ p)
    dq = np.polynomial.polynomial.polyder(q)
    c = float(np.polynomial.polynomial.polyval(1.0, dq))
    if c <= 1.0:
        return 1.0

    def f(phi: float) -> float:
        g1p = float(np.polynomial.polynomial.polyval(1.0 - phi, dq))
        return (1.0 - phi) * g1p * (1.0 - phi * c - phi * (1.0 - phi) * c * c) / (c - 1.0) - 1.0

    grid = np.linspace(0.0, 1.0, 20001)
    vals = np.array([f(x) for x in grid])
    i = int(np.argmax(vals <= 0.0))
    if vals[i] > 0.0:
        return 1.0
    lo, hi = grid[i - 1], grid[i]
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0.0 else (lo, mid)
    return float(0.5 * (lo + hi))


def observability_bounds(c: float, k3_over_k: float | None = None) -> tuple[float, float]:
    """Supplement, Eq. S5 and Figs. S1-S2: the lower bound phi_b (needs <k^3>/<k>;
    NaN without it) and the upper bound phi_B (depends on c only) of phi_c."""
    if c <= 1.0:
        raise ValueError("the bounds assume a giant component, c > 1")
    phi0 = (1.0 + c - math.sqrt((c + 3.0) * (c - 1.0))) / (2.0 * c)

    def rhs(phi: float) -> float:
        return (c - 1.0) / (1.0 - phi * c - phi * (1.0 - phi) * c * c)

    def first_root(line: Callable[[float], float]) -> float:
        grid = np.linspace(0.0, phi0 * (1.0 - 1e-9), 20001)
        vals = np.array([line(x) - rhs(x) for x in grid])
        i = int(np.argmax(vals <= 0.0))
        lo, hi = grid[max(i - 1, 0)], grid[i]
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if line(mid) - rhs(mid) > 0.0 else (lo, mid)
        return float(0.5 * (lo + hi))

    upper = first_root(lambda x: c * (1.0 - x))
    if k3_over_k is None:
        return math.nan, upper
    slope = 2.0 * c - k3_over_k + 1.0
    lower = first_root(lambda x: c + slope * x)
    return lower, upper
