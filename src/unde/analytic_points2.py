"""Closed-form and numerical results for the epidemic-type aftershock model
(PM-098; Ogata 1988) and the log Gaussian Cox process (PM-293; Moller,
Syversveen, Waagepetersen 1998).

Everything here is computed from the formulas of the two sources and is
independent of the simulation engines, so that the engines can be tested
against it.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "LGCP_CORRELATIONS",
    "etas_branching_ratio",
    "etas_compensator",
    "etas_expected_events",
    "etas_intensity",
    "etas_mean_productivity",
    "lgcp_correlation",
    "lgcp_count_variance",
    "lgcp_grid_count_variance",
    "lgcp_intensity",
    "lgcp_pair_correlation",
    "omori_integral",
]

Floats = NDArray[np.float64]

#: the correlation models of Table 1 of Moller et al. (1998) that are evaluated here (the
#: 'Bessel' model of the table is left out: its printed formula is not legible in the copy read)
LGCP_CORRELATIONS = ("gaussian", "exponential", "cardinal-sine", "stable", "hyperbolic", "spherical")


# ------------------------------------------------------------ PM-098 (Ogata 1988)
def omori_integral(t: Any, productivity: float, offset: float, exponent: float) -> Any:
    """Integral from 0 to ``t`` of the modified Omori function K / (s + c)^p
    (Ogata 1988, Eqs. 1 and 14): the expected number of direct aftershocks of
    a shock of the reference magnitude within ``t`` of it.  It grows without
    bound in ``t`` when p <= 1.
    """
    t = np.asarray(t, np.float64)
    k, c, p = float(productivity), float(offset), float(exponent)
    if abs(p - 1.0) < 1e-12:
        out = k * np.log1p(t / c)
    else:
        out = k * (np.power(t + c, 1.0 - p) - c ** (1.0 - p)) / (1.0 - p)
    return float(out) if out.ndim == 0 else out


def etas_mean_productivity(magnitude_effect: float, magnitude_slope: float) -> float:
    """Mean of exp(beta (M - M_r)) over the magnitudes of the model, which
    exceed M_r by an exponential amount with rate b ln 10 (Ogata 1988, Eqs. 2,
    3 and 16): b ln 10 / (b ln 10 - beta), infinite when beta >= b ln 10.
    """
    rate = float(magnitude_slope) * math.log(10.0)
    beta = float(magnitude_effect)
    return rate / (rate - beta) if beta < rate else math.inf


def etas_branching_ratio(productivity: float, offset: float, exponent: float,
                         magnitude_effect: float, magnitude_slope: float) -> float:
    """Expected number of direct aftershocks of one shock over all time:
    the integral of K / (t + c)^p, K c^(1-p) / (p - 1), times the mean
    productivity.  Infinite when p <= 1 (the integral diverges) or when the
    mean productivity is infinite.
    """
    p = float(exponent)
    mean = etas_mean_productivity(magnitude_effect, magnitude_slope)
    if p <= 1.0 or math.isinf(mean):
        return math.inf if productivity > 0.0 else 0.0
    return float(float(productivity) * float(offset) ** (1.0 - p) / (p - 1.0) * mean)


def _contributions(t: float, times: Any, magnitudes: Any, productivity: float, offset: float,
                   exponent: float, magnitude_effect: float, reference: float) -> tuple[Floats, Floats]:
    ts = np.asarray(times, np.float64)
    ms = np.asarray(magnitudes, np.float64)
    if ts.shape != ms.shape or ts.ndim != 1:
        raise ValueError("times and magnitudes must be lists of the same length")
    earlier = ts < t
    weight = float(productivity) * np.exp(float(magnitude_effect) * (ms[earlier] - float(reference)))
    return weight, t - ts[earlier]


def etas_intensity(t: float, times: Any, magnitudes: Any, background: float, productivity: float,
                   offset: float, exponent: float, magnitude_effect: float, reference: float) -> float:
    """Conditional intensity of the epidemic-type model at time ``t`` given
    the earlier shocks (Ogata 1988, Eq. 17 with Eq. 14):
    mu + sum over t_i < t of K exp(beta (m_i - M_r)) / (t - t_i + c)^p.
    """
    weight, lag = _contributions(float(t), times, magnitudes, productivity, offset, exponent,
                                 magnitude_effect, reference)
    return float(background) + float(np.sum(weight * np.power(lag + float(offset), -float(exponent))))


def etas_compensator(t: float, times: Any, magnitudes: Any, background: float, productivity: float,
                     offset: float, exponent: float, magnitude_effect: float, reference: float) -> float:
    """Integral of the conditional intensity from 0 to ``t`` (Ogata 1988,
    Eq. 25).  The shock times transformed by this function form a Poisson
    process of rate 1 if they come from the model (his Sec. 3.3).
    """
    weight, lag = _contributions(float(t), times, magnitudes, productivity, offset, exponent,
                                 magnitude_effect, reference)
    return float(background) * float(t) + float(np.sum(weight * omori_integral(lag, 1.0, offset, exponent)))


def etas_expected_events(until: float, background: float, productivity: float, offset: float,
                         exponent: float, magnitude_effect: float, magnitude_slope: float,
                         n: int = 4000) -> float:
    """Expected number of shocks in [0, ``until``] of the model started with
    no shocks at time 0.

    A background shock and all its descendants up to a time t after it number
    U(t) on average, where U(t) = 1 + integral over (0, t) of h(u) U(t - u) du
    and h(u) = E[exp(beta (M - M_r))] K / (u + c)^p is the mean rate of direct
    aftershocks.  The expected count is mu times the integral of U over
    (0, ``until``).  The equation is solved on ``n`` equal intervals with the
    integral of h over each interval taken exactly and U taken as linear on
    it.  Infinite when the mean productivity is infinite.
    """
    if until <= 0.0:
        return 0.0
    mean = etas_mean_productivity(magnitude_effect, magnitude_slope)
    if math.isinf(mean):
        return math.inf if productivity > 0.0 and background > 0.0 else float(background) * until
    grid = np.linspace(0.0, float(until), int(n) + 1)
    cumulative = np.asarray(omori_integral(grid, float(productivity) * mean, offset, exponent), np.float64)
    w = np.diff(cumulative)  # w[j - 1]: integral of h over the j-th interval
    if w[0] >= 2.0:
        raise ValueError("the grid is too coarse for these parameters: raise n")
    u = np.ones(int(n) + 1)
    for k in range(1, int(n) + 1):
        # U_k = 1 + sum_{j=1..k} w_j (U_{k-j} + U_{k-j+1}) / 2, solved for U_k
        tail = 0.5 * float(np.dot(w[1:k], u[k - 2::-1][:k - 1] + u[k - 1:0:-1])) if k > 1 else 0.0
        u[k] = (1.0 + 0.5 * w[0] * u[k - 1] + tail) / (1.0 - 0.5 * w[0])
    step = float(until) / int(n)
    return float(background) * step * float(np.sum(u) - 0.5 * (u[0] + u[-1]))


# ------------------------------------- PM-293 (Moller, Syversveen, Waagepetersen 1998)
def lgcp_correlation(name: str, distance: Any, scale: float) -> Any:
    """Isotropic correlation function r(a) of Table 1 of Moller et al. (1998)
    at the distance a, with the scale parameter beta:

    gaussian exp(-(a/beta)^2), exponential exp(-a/beta), cardinal-sine
    sin(a/beta) / (a/beta), stable exp(-sqrt(a/beta)), hyperbolic
    1 / (1 + a/beta), spherical 1 - 3a/(2 beta) + (a/beta)^3 / 2 for a < beta
    and 0 beyond.
    """
    x = np.abs(np.asarray(distance, np.float64)) / float(scale)
    if name == "gaussian":
        out = np.exp(-x * x)
    elif name == "exponential":
        out = np.exp(-x)
    elif name == "cardinal-sine":
        out = np.sinc(x / math.pi)
    elif name == "stable":
        out = np.exp(-np.sqrt(x))
    elif name == "hyperbolic":
        out = 1.0 / (1.0 + x)
    elif name == "spherical":
        out = np.where(x < 1.0, 1.0 - 1.5 * x + 0.5 * x ** 3, 0.0)
    else:
        raise ValueError(f"unknown correlation function {name!r}; known: {LGCP_CORRELATIONS}")
    return float(out) if out.ndim == 0 else out


def lgcp_intensity(mean: float, variance: float) -> float:
    """Intensity of the process, the expected number of points per unit
    area: rho = exp(mu + sigma^2 / 2) (Moller et al. 1998, Eq. 3)."""
    return math.exp(float(mean) + 0.5 * float(variance))


def lgcp_pair_correlation(name: str, distance: Any, variance: float, scale: float) -> Any:
    """Pair correlation function g(a) = exp(sigma^2 r(a)) (Moller et al.
    1998, Eq. 4)."""
    out = np.exp(float(variance) * np.asarray(lgcp_correlation(name, distance, scale), np.float64))
    return float(out) if out.ndim == 0 else out


def lgcp_count_variance(name: str, mean: float, variance: float, scale: float) -> float:
    """Variance of the number of points in the unit square (Moller et al.
    1998, Sec. 2): rho + rho^2 (integral over pairs of places s, t in the
    square of exp(sigma^2 r(s - t)), minus 1).

    The four-fold integral is reduced to a double one: the difference of two
    uniform coordinates has the density 1 - |u| on (-1, 1).
    """
    from scipy import integrate

    rho = lgcp_intensity(mean, variance)

    def excess(v: float, u: float) -> float:
        g = math.exp(float(variance) * float(lgcp_correlation(name, math.hypot(u, v), scale)))
        return 4.0 * (1.0 - u) * (1.0 - v) * (g - 1.0)

    extra = integrate.dblquad(excess, 0.0, 1.0, 0.0, 1.0, epsabs=1e-11, epsrel=1e-10)[0]
    return rho + rho * rho * float(extra)


def lgcp_grid_count_variance(name: str, mean: float, variance: float, scale: float, grid: int) -> float:
    """Variance of the number of points in the unit square for the process
    as it is simulated on a grid of ``grid`` x ``grid`` cells (Moller et al.
    1998, Sec. 6: the field is constant in a cell, at its value at the
    centre): rho + rho^2 (mean over pairs of cells of exp(sigma^2 r(d)),
    minus 1), with d the distance between the centres.  Exact for the
    discretised process; it tends to :func:`lgcp_count_variance` as the grid
    is refined.
    """
    m = int(grid)
    rho = lgcp_intensity(mean, variance)
    lag = np.arange(m, dtype=np.float64)
    count = np.where(lag == 0, float(m), 2.0 * (m - lag))  # pairs of cells in a row at each lag
    d = np.hypot(lag[:, None], lag[None, :]) / m
    g = np.exp(float(variance) * np.asarray(lgcp_correlation(name, d, scale), np.float64))
    pairs = float(np.sum(count[:, None] * count[None, :] * (g - 1.0))) / float(m) ** 4
    return rho + rho * rho * pairs
