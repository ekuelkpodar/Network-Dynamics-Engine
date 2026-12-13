"""Closed-form results for the household epidemic with two levels of mixing
(PM-264), the spatio-temporal self-exciting point process (PM-096) and the
topic-aware cascade (PM-103).  The functions are re-exported by
:mod:`unde.analytic`.

Each function names the equation of its source, or says that it follows from
the implemented rule and is not printed in the source.  For PM-264 the
equation numbers are those of Ball, Mollison, Scalia-Tomba, Ann. Appl. Probab.
7, 46-89 (1997); for PM-096 those of Reinhart, Statist. Sci. 33, 299-318
(2018); for PM-103 those of Barbieri, Bonchi, Manco, Knowl. Inf. Syst. 37,
555-584 (2013).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

Floats = NDArray[np.float64]

__all__ = [
    "gontcharoff", "great_circle_outbreak_fraction", "great_circle_threshold", "hawkes_cluster_size",
    "household_final_size_pmf", "household_mean_final_size", "household_severity_transform",
    "infectious_period_transform", "spatial_hawkes_expected_events", "spatial_hawkes_intensity",
    "spatial_hawkes_kernel", "spatial_hawkes_rescaled_times", "topic_link_strength",
    "two_level_critical_global_rate", "two_level_final_fraction", "two_level_mean_clump",
    "two_level_outbreak_probability", "two_level_threshold",
]

#: the triangular systems of the household formulas lose accuracy for large
#: households (the source, end of Sec. 3.2: 'perhaps n = 50 or 100')
HOUSEHOLD_SIZE_LIMIT = 30


# ------------------------------------------------ household epidemic (PM-264)
def infectious_period_transform(theta: float, period: str = "exponential", mean: float = 1.0,
                                shape: float = 2.0) -> float:
    """phi(theta) = E[exp(-theta T_I)] (Sec. 3.2) for the three distributions of
    the infectious period T_I the source uses: ``exponential`` (Fig. 2),
    ``constant`` (the Reed-Frost case, Sec. 3.1) and ``gamma`` with the given
    shape (Sec. 5.1 uses shape 2), each with the given mean."""
    if period == "exponential":
        return 1.0 / (1.0 + theta * mean)
    if period == "constant":
        return math.exp(-theta * mean)
    if period == "gamma":
        return float((1.0 + theta * mean / shape) ** (-shape))
    raise ValueError(f"unknown infectious period distribution {period!r}")


def gontcharoff(x: float, u: Sequence[float], n: int) -> list[float]:
    """G_0(x | U), ..., G_n(x | U): the Gontcharoff polynomials attached to the
    sequence U = u_0, u_1, ..., from the triangular system of Eq. (3.1):
    sum over j = 0..i of u_j^(i - j) / (i - j)! G_j(x | U) = x^i / i!."""
    out: list[float] = []
    for i in range(n + 1):
        rest = sum(u[j] ** (i - j) / math.factorial(i - j) * out[j] for j in range(i))
        out.append(x ** i / math.factorial(i) - rest)
    return out


def _transform(period: str, mean: float, shape: float) -> Callable[[float], float]:
    return lambda theta: infectious_period_transform(theta, period, mean, shape)


def household_mean_final_size(n: int, a: int, local_rate: float, period: str = "exponential",
                              mean: float = 1.0, shape: float = 2.0, escape: float = 1.0) -> float:
    """Mean number of the ``n`` initial susceptibles of one group that are
    ultimately infected when ``a`` members have just been infected and every
    susceptible independently avoids infection from outside with probability
    ``escape``: mu_(n,a) of Eq. (3.6) for ``escape`` = 1, and Eq. (3.10)
    otherwise.  q_i = phi(local_rate i), alpha_i = G_(i-1)(1 | V), v_i = q_(i+1)."""
    if n == 0:
        return 0.0
    phi = _transform(period, mean, shape)
    alpha = gontcharoff(1.0, [phi(local_rate * (i + 1)) for i in range(n)], n - 1)
    total = 0.0
    for i in range(1, n + 1):
        total += (math.factorial(n) / math.factorial(n - i) * phi(local_rate * i) ** (n + a - i)
                  * escape ** i * alpha[i - 1])
    return n - total


def household_final_size_pmf(n: int, a: int, local_rate: float, period: str = "exponential",
                             mean: float = 1.0, shape: float = 2.0, escape: float = 1.0) -> Floats:
    """P(T = k), k = 0..n: the distribution of the number of the ``n`` initial
    susceptibles of one group ultimately infected, with ``a`` initial
    infectives and outside infection avoided with probability ``escape``.
    Solves the triangular system of Eq. (3.12):
    sum over i = 0..k of C(n - i, k - i) P_i / (q_(n-k)^(a+i) escape^(n-k)) = C(n, k)."""
    phi = _transform(period, mean, shape)
    p = np.zeros(n + 1)
    for k in range(n + 1):
        q = phi(local_rate * (n - k))
        rest = sum(math.comb(n - i, k - i) * p[i] / (q ** (a + i) * escape ** (n - k)) for i in range(k))
        p[k] = (math.comb(n, k) - rest) * q ** (a + k) * escape ** (n - k)
    return p


def household_severity_transform(n: int, a: int, theta: float, local_rate: float,
                                 period: str = "exponential", mean: float = 1.0,
                                 shape: float = 2.0) -> float:
    """psi_(n,a)(theta) = E[exp(-theta T_A)], T_A the sum of the infectious
    periods of everyone infected in one group that starts with ``n``
    susceptibles and ``a`` infectives: Eq. (3.5) at s = 1,
    sum over i = 0..n of n! / (n - i)! phi(theta + local_rate i)^(n + a - i) G_i(1 | U),
    with u_i = phi(theta + local_rate i)."""
    phi = _transform(period, mean, shape)
    u = [phi(theta + local_rate * i) for i in range(n + 1)]
    g = gontcharoff(1.0, u, n)
    return float(sum(math.factorial(n) / math.factorial(n - i) * u[i] ** (n + a - i) * g[i]
                     for i in range(n + 1)))


def _shares(shares: Sequence[float]) -> Floats:
    pi = np.asarray(shares, np.float64)
    if pi.ndim != 1 or pi.size == 0 or np.any(pi < 0) or abs(float(pi.sum()) - 1.0) > 1e-9:
        raise ValueError("shares must be non-negative and sum to 1")
    return pi


def two_level_mean_clump(local_rate: float, shares: Sequence[float], period: str = "exponential",
                         mean: float = 1.0, shape: float = 2.0) -> float:
    """mu, the mean size of an outbreak that uses local infections only and
    starts with one individual chosen at random: the sum over n of
    (1 + mu_(n-1,1)) pi_n (Sec. 3.5, below Eq. 3.32).  ``shares[n - 1]`` is
    pi_n, the fraction of individuals who live in a group of size n."""
    pi = _shares(shares)
    return float(sum(pi[n - 1] * (1.0 + household_mean_final_size(n - 1, 1, local_rate, period, mean, shape))
                     for n in range(1, pi.size + 1) if pi[n - 1] > 0))


def two_level_threshold(local_rate: float, global_rate: float, shares: Sequence[float],
                        period: str = "exponential", mean: float = 1.0, shape: float = 2.0) -> float:
    """R_* = mu R_G with R_G = global_rate E[T_I]: Eq. (3.14) for equal groups
    and Eq. (3.31) in general.  A global epidemic is possible, in the limit of
    many groups, if and only if R_* > 1."""
    return global_rate * mean * two_level_mean_clump(local_rate, shares, period, mean, shape)


def two_level_critical_global_rate(local_rate: float, shares: Sequence[float],
                                   period: str = "exponential", mean: float = 1.0,
                                   shape: float = 2.0) -> float:
    """The global rate at which R_* = 1 (the values printed in the caption of
    Fig. 2): 1 / (mu E[T_I])."""
    return 1.0 / (mean * two_level_mean_clump(local_rate, shares, period, mean, shape))


def _expected_fraction(z: float, local_rate: float, global_rate: float, pi: Floats, period: str,
                       mean: float, shape: float) -> float:
    """Right-hand side of Eq. (3.35) as a function of z."""
    escape = math.exp(-global_rate * z * mean)
    return float(sum(pi[n - 1] / n * household_mean_final_size(n, 0, local_rate, period, mean, shape, escape)
                     for n in range(1, pi.size + 1) if pi[n - 1] > 0))


def two_level_final_fraction(local_rate: float, global_rate: float, shares: Sequence[float],
                             period: str = "exponential", mean: float = 1.0, shape: float = 2.0) -> float:
    """z, the expected fraction of the initial susceptibles infected by a
    global epidemic: the root in (0, 1) of Eq. (3.24) (equal groups) or
    Eq. (3.35), z = sum over n of pi_n mu~_(n,0) / n with outside infection
    avoided with probability exp(-global_rate z E[T_I]).  0 when R_* <= 1."""
    pi = _shares(shares)
    if two_level_threshold(local_rate, global_rate, shares, period, mean, shape) <= 1.0:
        return 0.0

    def gap(z: float) -> float:
        return _expected_fraction(z, local_rate, global_rate, pi, period, mean, shape) - z

    low = 1e-9
    while gap(low) <= 0.0 and low < 0.5:  # just above threshold the root is close to 0
        low *= 10.0
    if gap(low) <= 0.0:
        return 0.0
    return float(brentq(gap, low, 1.0, xtol=1e-13, rtol=1e-13))


def two_level_outbreak_probability(local_rate: float, global_rate: float, shares: Sequence[float],
                                   period: str = "exponential", mean: float = 1.0,
                                   shape: float = 2.0) -> float:
    """Probability that one infective chosen at random in a large population
    starts a global epidemic: 1 - tau, with tau the smallest root in [0, 1] of
    f(s) = s, where f(s) = sum over n of pi_n psi_(n-1,1)(global_rate (1 - s))
    (Eq. 3.15 for equal groups; the size-biased single-type branching process
    of Sec. 3.5 otherwise)."""
    pi = _shares(shares)
    if two_level_threshold(local_rate, global_rate, shares, period, mean, shape) <= 1.0:
        return 0.0

    def f(s: float) -> float:
        return float(sum(pi[n - 1] * household_severity_transform(n - 1, 1, global_rate * (1.0 - s),
                                                                 local_rate, period, mean, shape)
                         for n in range(1, pi.size + 1) if pi[n - 1] > 0))

    tau = 0.0
    for _ in range(100_000):  # f is increasing and convex: the iteration rises to the smallest root
        nxt = f(tau)
        if abs(nxt - tau) < 1e-14:
            break
        tau = nxt
    return 1.0 - tau


def great_circle_threshold(n: int, p_local: float, p_global: float) -> float:
    """R_* = N p_G (1 + p_L) / (1 - p_L) for individuals on a ring with
    independent local links to the two neighbours and global links between
    every pair (the 'great circle' model, end of Sec. 2.3)."""
    return n * p_global * (1.0 + p_local) / (1.0 - p_local)


def great_circle_outbreak_fraction(n: int, p_local: float, p_global: float) -> float:
    """zeta, the probability of a large outbreak and the fraction it infects in
    the great circle model: the largest root of 1 - zeta = G_pi(exp(-N p_G zeta))
    with G_pi(s) = (1 - p_L)^2 s / (1 - p_L s)^2 (Sec. 2.3).  0 when R_* <= 1."""
    if great_circle_threshold(n, p_local, p_global) <= 1.0:
        return 0.0

    def gap(zeta: float) -> float:
        s = math.exp(-n * p_global * zeta)
        return 1.0 - zeta - (1.0 - p_local) ** 2 * s / (1.0 - p_local * s) ** 2

    low = 1e-9
    while gap(low) <= 0.0 and low < 0.5:
        low *= 10.0
    return float(brentq(gap, low, 1.0, xtol=1e-13, rtol=1e-13))


# ------------------------------- spatio-temporal self-exciting process (PM-096)
def spatial_hawkes_kernel(dx: Any, dy: Any, dt: Any, offspring: float, decay: float,
                          bandwidth: float) -> Any:
    """The triggering function of Sec. 4.2 for one type of event,
    g(s, t) = m / (2 pi omega sigma^2) exp(-t / omega) exp(-|s|^2 / (2 sigma^2))
    for t > 0 and 0 otherwise.  Its integral over the plane and all t > 0 is m."""
    lag = np.asarray(dt, np.float64)
    r2 = np.asarray(dx, np.float64) ** 2 + np.asarray(dy, np.float64) ** 2
    scale = offspring / (2.0 * math.pi * decay * bandwidth ** 2)
    with np.errstate(over="ignore"):
        value = scale * np.exp(-np.maximum(lag, 0.0) / decay) * np.exp(-r2 / (2.0 * bandwidth ** 2))
    return np.where(lag > 0.0, value, 0.0)


def spatial_hawkes_intensity(x: float, y: float, t: float, events_x: Any, events_y: Any, events_t: Any,
                             background: float, offspring: float, decay: float, bandwidth: float,
                             width: float, height: float) -> float:
    """The conditional intensity of Eq. (2) at place (x, y) and time t given
    the earlier events: the background rate inside the rectangle
    [0, width] x [0, height] plus the triggering function of every event
    before t."""
    inside = 0.0 <= x <= width and 0.0 <= y <= height
    ex, ey, et = (np.asarray(v, np.float64) for v in (events_x, events_y, events_t))
    return float((background if inside else 0.0)
                 + np.sum(spatial_hawkes_kernel(x - ex, y - ey, t - et, offspring, decay, bandwidth)))


def hawkes_cluster_size(offspring: float) -> float:
    """Expected number of events in a cluster, its background event included:
    1 / (1 - m) for m < 1 (Sec. 2.1), infinite otherwise."""
    return 1.0 / (1.0 - offspring) if offspring < 1.0 else math.inf


def spatial_hawkes_expected_events(until: float, rate: float, offspring: float, decay: float) -> float:
    """Expected number of events before time ``until`` anywhere in the plane,
    for a process that starts empty at time 0 with ``rate`` background events
    per unit time.  Not printed in the source: the expected rate r(t) obeys
    r(t) = rate + (m / omega) * integral of exp(-(t - s) / omega) r(s) ds, so
    r(t) = rate [1 - m exp(-(1 - m) t / omega)] / (1 - m), which is integrated
    here (the limit is taken at m = 1)."""
    m, w = float(offspring), float(decay)
    if abs(1.0 - m) < 1e-9:
        return rate * (until + until ** 2 / (2.0 * w))
    k = (1.0 - m) / w
    return rate / (1.0 - m) * (until + m * math.expm1(-k * until) / k)


def spatial_hawkes_rescaled_times(times: Any, rate: float, offspring: float, decay: float) -> Floats:
    """The event times transformed by the integrated intensity of the process
    seen in time only, Lambda(t) = rate t + m * sum over earlier events of
    (1 - exp(-(t - t_i) / omega)), where ``rate`` is the background rate
    integrated over the region (the time intensity lambda_X of Sec. 3.3 with
    the whole plane as X).  If ``times`` come from the model, the differences
    of the result are independent exponential variables with mean 1 (the
    time-rescaling property of a conditional intensity; not printed in the
    source)."""
    t = np.asarray(times, np.float64)
    out = np.empty(t.size)
    decaying = 0.0  # sum over earlier events of exp(-(t - t_i) / omega)
    last = 0.0
    for i in range(t.size):
        decaying *= math.exp(-(t[i] - last) / decay)
        out[i] = rate * t[i] + offspring * (i - decaying)
        decaying += 1.0
        last = float(t[i])
    return out


# -------------------------------------------------- topic-aware cascade (PM-103)
def topic_link_strength(topic_mix: Any, topic_values: Any) -> Any:
    """Eq. (1): the probability (or, in the threshold model, the weight of
    Eq. 2) of a link for an item, sum over topics z of gamma_z p^z.
    ``topic_values`` holds the topic-wise values along its last axis."""
    gamma = np.asarray(topic_mix, np.float64)
    return np.asarray(topic_values, np.float64) @ gamma
