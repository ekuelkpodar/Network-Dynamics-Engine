"""Exact and closed-form results for three models run by engine E5: the
renewal-equation epidemic (PM-164), the SEISMIC reshare model (PM-144) and the
long-term citation model (PM-196).  The functions are re-exported by
:mod:`unde.analytic`.

Each function names the equation of its source, or says that it follows from
the implemented rule and is not printed in the source.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaincc, gammaln, ndtr

Floats = NDArray[np.float64]

__all__ = [
    "ageing_attachment_count_pmf", "case_reproduction_numbers", "citation_curve", "citation_impact_time",
    "citation_ultimate_impact", "delayed_offspring_final_mean", "instantaneous_reproduction_numbers",
    "plateau_power_cdf", "plateau_power_density", "plateau_power_partial_mean",
    "renewal_case_reproduction_number", "renewal_growth_rate", "renewal_reproduction_number",
    "seismic_effective_degree", "seismic_final_size", "seismic_infectiousness",
]


# ---------------------------------------------------- renewal-equation epidemic
def _gamma_shape_scale(mean: float, sd: float) -> tuple[float, float]:
    if mean <= 0.0 or sd <= 0.0:
        raise ValueError("the generation time needs a positive mean and standard deviation")
    return (mean / sd) ** 2, sd * sd / mean


def renewal_reproduction_number(growth_rate: float, mean: float, sd: float) -> float:
    """The reproduction number of an epidemic that grows as exp(r t), for a
    gamma generation-time distribution w with the given mean and standard
    deviation: R = 1 / integral of w(s) exp(-r s) ds (Fraser 2007, Eq. 12),
    which for the gamma density is (1 + r sd^2 / mean)^((mean / sd)^2).
    Needs r > -mean / sd^2."""
    shape, scale = _gamma_shape_scale(mean, sd)
    if 1.0 + growth_rate * scale <= 0.0:
        raise ValueError("the growth rate is below -mean / sd^2: the integral of Eq. 12 diverges")
    return float((1.0 + growth_rate * scale) ** shape)


def renewal_growth_rate(reproduction_number: float, mean: float, sd: float) -> float:
    """The exponential growth rate r that Eq. 12 of Fraser (2007) pairs with a
    reproduction number, for a gamma generation time: the inverse of
    :func:`renewal_reproduction_number`.  Negative for R < 1."""
    shape, scale = _gamma_shape_scale(mean, sd)
    if reproduction_number <= 0.0:
        raise ValueError("the reproduction number must be positive")
    return float((reproduction_number ** (1.0 / shape) - 1.0) / scale)


def renewal_case_reproduction_number(t: float, reproduction_number: float, factor: float,
                                     change_time: float, mean: float, sd: float) -> float:
    """The case reproduction number R_c(t), the mean number of people someone
    infected at time t infects, when the instantaneous reproduction number is
    R before ``change_time`` and ``factor`` * R from then on, for a gamma
    generation time: R_c(t) = integral of R(t + s) w(s) ds (Fraser 2007, Eq. 8)
    = R [W(change_time - t) + factor (1 - W(change_time - t))], with W the
    cumulative distribution of the generation time."""
    shape, scale = _gamma_shape_scale(mean, sd)
    gap = change_time - t
    before = 0.0 if gap <= 0.0 else 1.0 - float(gammaincc(shape, gap / scale))
    return float(reproduction_number * (before + factor * (1.0 - before)))


def instantaneous_reproduction_numbers(incidence: Any, weights: Any) -> Floats:
    """R(t_i) = I_i / sum_j w_j I_(i-j) for an incidence series I_0, I_1, ...
    and generation-time weights w_0, w_1, ... (Fraser 2007, Eq. 9).  Incidence
    before the series is taken as 0; where the denominator is 0 the result is
    not a number."""
    inc = np.asarray(incidence, np.float64)
    w = np.asarray(weights, np.float64)
    pressure = np.convolve(inc, w)[: inc.size]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.where(pressure > 0.0, inc / pressure, np.nan), np.float64)


def case_reproduction_numbers(incidence: Any, weights: Any) -> Floats:
    """R_c(t_i) = sum_j I_(i+j) w_j / sum_k I_(i+j-k) w_k (Fraser 2007, Eq. 10).
    It needs the incidence up to n intervals after t_i, n + 1 being the number
    of weights; later entries are not a number."""
    inc = np.asarray(incidence, np.float64)
    w = np.asarray(weights, np.float64)
    r = instantaneous_reproduction_numbers(inc, w)
    out = np.full(inc.size, np.nan)
    for i in range(inc.size - w.size + 1):
        # I_(i+j) / (sum_k I_(i+j-k) w_k) is R(t_(i+j)); a day without incidence contributes 0
        later = r[i:i + w.size]
        out[i] = float(np.dot(np.where(np.isnan(later), 0.0, later), w))
    return out


# ------------------------------------------------- reshare model (SEISMIC)
def _plateau_constant(s0: float, theta: float) -> float:
    if s0 <= 0.0 or theta <= 0.0:
        raise ValueError("the memory kernel needs a positive plateau length and exponent")
    return theta / ((1.0 + theta) * s0)


def plateau_power_density(s: Any, s0: float, theta: float) -> Any:
    """The memory kernel phi(s) = c for 0 < s <= s0 and c (s / s0)^-(1 + theta)
    beyond (Zhao et al. 2015, Eq. 9), with c = theta / ((1 + theta) s0) so that
    it integrates to 1."""
    c = _plateau_constant(s0, theta)
    x = np.asarray(s, np.float64)
    tail = c * np.maximum(x, s0) ** -(1.0 + theta) * s0 ** (1.0 + theta)
    return np.where(x <= 0.0, 0.0, np.where(x <= s0, c, tail))


def plateau_power_cdf(s: Any, s0: float, theta: float) -> Any:
    """Integral of the memory kernel :func:`plateau_power_density` from 0 to s."""
    c = _plateau_constant(s0, theta)
    x = np.maximum(np.asarray(s, np.float64), 0.0)
    tail = c * s0 + c * s0 / theta * (1.0 - (np.maximum(x, s0) / s0) ** -theta)
    return np.where(x <= s0, c * x, tail)


def plateau_power_partial_mean(s: Any, s0: float, theta: float) -> Any:
    """Integral of y phi(y) from 0 to s for the memory kernel
    :func:`plateau_power_density` (the exponent must not be 1)."""
    if theta == 1.0:
        raise ValueError("the closed form needs an exponent different from 1")
    c = _plateau_constant(s0, theta)
    x = np.maximum(np.asarray(s, np.float64), 0.0)
    big = np.maximum(x, s0)
    tail = 0.5 * c * s0 * s0 + c * s0 ** (1.0 + theta) * (big ** (1.0 - theta) - s0 ** (1.0 - theta)) / (1.0 - theta)
    return np.where(x <= s0, 0.5 * c * x * x, tail)


def _history(times: Any, degrees: Any, t: float) -> tuple[Floats, Floats]:
    ts = np.asarray(times, np.float64)
    ns = np.asarray(degrees, np.float64)
    if ts.ndim != 1 or ts.shape != ns.shape or ts.size == 0:
        raise ValueError("times and degrees must be lists of equal length, starting with the original post")
    keep = ts <= t
    return ts[keep], ns[keep]


def seismic_effective_degree(times: Any, degrees: Any, t: float, s0: float, theta: float) -> float:
    """The effective cumulative degree N^e_t = sum_i n_i integral of phi from 0
    to t - t_i over the posts up to time t (Zhao et al. 2015, Table 1).
    ``times`` and ``degrees`` list the original post first."""
    ts, ns = _history(times, degrees, t)
    return float(np.dot(ns, plateau_power_cdf(t - ts, s0, theta)))


def seismic_infectiousness(times: Any, degrees: Any, t: float, s0: float, theta: float,
                           smoothed: bool = True) -> float:
    """The estimate of the infectiousness at time t from the posts up to t
    (the original post first in ``times`` and ``degrees``).

    ``smoothed=False``: the maximum-likelihood estimate for a constant
    infectiousness, R_t / N^e_t (Zhao et al. 2015, Eq. 3).  ``smoothed=True``:
    the estimate weighted by the triangular kernel K_t(s) = max(1 - 2 s / t, 0)
    (Eqs. 5 and 6),

        sum_(i >= 1) K_t(t - t_i) / sum_(i >= 0) n_i integral_(t_i)^t K_t(t - s) phi(s - t_i) ds,

    with the integral in closed form: on its support the kernel is
    (2 s - t) / t, so with x = s - t_i the integrand is
    ((2 t_i - t) + 2 x) phi(x) / t.  Not a number when the denominator is 0."""
    ts, ns = _history(times, degrees, t)
    if t <= 0.0:
        return math.nan
    if not smoothed:
        exposed = float(np.dot(ns, plateau_power_cdf(t - ts, s0, theta)))
        return (ts.size - 1) / exposed if exposed > 0.0 else math.nan
    weight = np.maximum(1.0 - 2.0 * (t - ts[1:]) / t, 0.0)
    low = np.maximum(0.5 * t - ts, 0.0)
    high = t - ts
    mass = plateau_power_cdf(high, s0, theta) - plateau_power_cdf(low, s0, theta)
    moment = plateau_power_partial_mean(high, s0, theta) - plateau_power_partial_mean(low, s0, theta)
    exposed = float(np.dot(ns, ((2.0 * ts - t) * mass + 2.0 * moment) / t))
    return float(weight.sum()) / exposed if exposed > 0.0 else math.nan


def seismic_final_size(times: Any, degrees: Any, t: float, mean_degree: float, s0: float, theta: float,
                       alpha: float = 1.0, gamma: float = 1.0, infectiousness: float | None = None) -> float:
    """The predicted final number of reshares from the posts up to time t,

        R_t + alpha p (N_t - N^e_t) / (1 - gamma p n*)

    (Zhao et al. 2015, Eq. 8; with alpha = gamma = 1 it is the conditional
    expectation of Proposition 4.1, Eq. 7, for a constant infectiousness p).
    ``infectiousness`` is p; if not given, the smoothed estimate of
    :func:`seismic_infectiousness` is used.  Infinite when gamma p n* >= 1."""
    ts, ns = _history(times, degrees, t)
    p = seismic_infectiousness(ts, ns, t, s0, theta) if infectiousness is None else float(infectiousness)
    if math.isnan(p):
        return math.nan
    if gamma * p * mean_degree >= 1.0:
        return math.inf
    waiting = float(ns.sum()) - float(np.dot(ns, plateau_power_cdf(t - ts, s0, theta)))
    return (ts.size - 1) + alpha * p * waiting / (1.0 - gamma * p * mean_degree)


def delayed_offspring_final_mean(rate: float, first_weight: float, weight: float) -> float:
    """Expected number of events after the first one when the first event has
    ``rate`` * ``first_weight`` direct successors on average and every later
    event ``rate`` * ``weight``: rate first_weight / (1 - rate weight)
    (Zhao et al. 2015, Proposition 4.1 at time 0).  Infinite at or above the
    critical value rate * weight = 1."""
    if rate * weight >= 1.0:
        return math.inf
    return rate * first_weight / (1.0 - rate * weight)


# ------------------------------------------------------- long-term citations
def citation_curve(t: Any, fitness: float, immediacy: float, longevity: float,
                   attractiveness: float = 30.0) -> Any:
    """Cumulative citations at age t: m (exp(lambda Phi((ln t - mu) / sigma)) - 1)
    (Wang, Song, Barabási 2013, Eq. 3), Phi being the cumulative normal
    distribution.  For the implemented process this is the exact mean count."""
    age = np.asarray(t, np.float64)
    with np.errstate(divide="ignore"):
        x = (np.log(age) - immediacy) / longevity
    return attractiveness * np.expm1(fitness * ndtr(x))


def citation_ultimate_impact(fitness: float, attractiveness: float = 30.0) -> float:
    """Citations over the whole lifetime: m (exp(lambda) - 1) (Wang, Song,
    Barabási 2013, Eq. 6)."""
    return float(attractiveness * math.expm1(fitness))


def citation_impact_time(immediacy: float) -> float:
    """The impact time T* = exp(mu) (Wang, Song, Barabási 2013, Eq. 7)."""
    return float(math.exp(immediacy))


def ageing_attachment_count_pmf(k: Any, t: float, fitness: float, immediacy: float, longevity: float,
                                attractiveness: float) -> Any:
    """Probability of exactly k events by age t for the process whose rate is
    fitness (count + m) P(t) with P the log-normal density.

    Not printed in the source.  On the clock u = Phi((ln t - mu) / sigma) the
    process is a linear birth process with immigration, whose count is
    negative binomial: Gamma(k + m) / (k! Gamma(m)) q^m (1 - q)^k with
    q = exp(-fitness u).  Its mean is Eq. 3 of the source."""
    u = float(ndtr((math.log(t) - immediacy) / longevity)) if t > 0.0 else 0.0
    kk = np.asarray(k, np.float64)
    if fitness * u == 0.0:
        return np.where(kk == 0, 1.0, 0.0)
    log_q = -fitness * u
    log_pmf = (gammaln(kk + attractiveness) - gammaln(kk + 1.0) - gammaln(attractiveness)
               + attractiveness * log_q + kk * math.log(-math.expm1(log_q)))
    return np.exp(log_pmf)
