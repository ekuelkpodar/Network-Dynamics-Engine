"""Exact and closed-form results for three models of activity over time:
novelty-decay attention (PM-195), the cascading Poisson activity model
(PM-228) and the Galves–Löcherbach neuron network (PM-242).  The functions
are re-exported by :mod:`unde.analytic`.

Each function states the assumption under which its result holds.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaincinv

Floats = NDArray[np.float64]

__all__ = [
    "cascading_poisson_event_rate", "cascading_poisson_interval_cdf", "discounted_growth_count_moments",
    "discounted_growth_log_moments", "novelty_half_life", "spike_chain_driven_rate",
    "spike_interval_covariance_bound",
]


def _discounts(rate: float, exponent: float, steps: int) -> Floats:
    t = np.arange(1, steps + 1, dtype=np.float64)
    return np.asarray(np.exp(-rate * (t**exponent - 1.0)), np.float64)


# ------------------------------------------------------ novelty-decay attention
def novelty_half_life(rate: float, exponent: float) -> float:
    """The time tau by which half of the total novelty has been spent: the
    integral of exp(-a t^b) from 0 to tau is half its integral from 0 to
    infinity (Wu and Huberman 2007, Eq. 5; 69 minutes for a = b = 0.4).

    The integral to tau is Gamma(1/b) P(1/b, a tau^b) / (b a^(1/b)) with P the
    regularised incomplete gamma function, so tau = (x / a)^(1/b) where
    P(1/b, x) = 1/2.  Needs a > 0 and b > 0."""
    if rate <= 0.0 or exponent <= 0.0:
        raise ValueError("the half-life needs a positive rate and exponent")
    return float((gammaincinv(1.0 / exponent, 0.5) / rate) ** (1.0 / exponent))


def discounted_growth_count_moments(mu: float, mean_to_variance: float, rate: float, exponent: float,
                                    steps: int) -> tuple[float, float]:
    """Exact mean and variance of N_t / N_0 after ``steps`` steps of
    N_t = (1 + r_t X_t) N_(t-1) with independent X_t of mean mu and variance
    mu / mean_to_variance and r_t = exp(-a (t^b - 1)): the mean is the product
    of (1 + r_s mu) and the second moment the product of
    (1 + 2 r_s mu + r_s^2 (mu^2 + sigma^2)).  Holds for any distribution of X."""
    r = _discounts(rate, exponent, steps)
    variance = mu / mean_to_variance
    mean = float(np.prod(1.0 + r * mu))
    second = float(np.prod(1.0 + 2.0 * r * mu + r * r * (mu * mu + variance)))
    return mean, second - mean * mean


def discounted_growth_log_moments(mu: float, mean_to_variance: float, rate: float, exponent: float,
                                  steps: int) -> tuple[float, float]:
    """Mean and variance of the discounted sum of r_s X_s over s = 1 .. steps,
    which approximates log(N_t / N_0) when the X are small (Wu and Huberman
    2007, Eq. 2): mu sum r_s and sigma^2 sum r_s^2.  The log growth itself lies
    between this sum and the sum minus half the sum of (r_s X_s)^2, because
    x - x^2 / 2 <= log(1 + x) <= x for x >= 0.

    Eq. 3 of the source's preprint prints the variance as sigma^2 sum r_s; for
    independent X it is sigma^2 sum r_s^2, which is what is returned."""
    r = _discounts(rate, exponent, steps)
    return float(mu * r.sum()), float(mu / mean_to_variance * np.sum(r * r))


# ----------------------------------------------------------- cascading Poisson
def _mean_burst(burst_sizes: Any) -> float:
    p = np.asarray(burst_sizes, np.float64)
    return float(np.dot(np.arange(p.size), p / p.sum()))


def cascading_poisson_event_rate(per_week: float, burst_rate: float, burst_sizes: Any) -> float:
    """Long-run number of events per hour of the cascading Poisson process
    when the weekly and daily profiles are flat, so that primary events come at
    the constant rate lam = per_week / 168 per hour outside active intervals.

    The process then renews at every end of an active interval: a cycle is a
    wait of mean 1 / lam followed by an interval of k further events with gaps
    of mean 1 / burst_rate, and holds 1 + k events, so the rate is
    (1 + m) / (1 / lam + m / burst_rate) with m the mean of k.  Exact (renewal
    reward theorem).  With profiles that are not flat the same holds only when
    little time is spent in active intervals, the rate then being
    per_week (1 + m) per week."""
    m = _mean_burst(burst_sizes)
    lam = per_week / 168.0
    return (1.0 + m) / (1.0 / lam + m / burst_rate)


def cascading_poisson_interval_cdf(tau: Any, per_week: float, burst_rate: float, burst_sizes: Any) -> Any:
    """Distribution function of the time between successive events of the
    cascading Poisson process with flat weekly and daily profiles: of every
    1 + m gaps on average, m are inside an active interval (exponential with
    rate burst_rate) and one is a wait for the next primary event (exponential
    with rate per_week / 168), so the gaps are a mixture of the two with weights
    m / (1 + m) and 1 / (1 + m).  Exact for the long-run share of gaps."""
    m = _mean_burst(burst_sizes)
    t = np.asarray(tau, np.float64)
    lam = per_week / 168.0
    return (m * -np.expm1(-burst_rate * t) - np.expm1(-lam * t)) / (1.0 + m)


# ------------------------------------------------------------------ spike chains
def spike_chain_driven_rate(floor: float, gain: float, weight: float = 1.0) -> float:
    """Exact long-run spiking rate of a neuron whose only input is one neuron
    that has no input itself, for the kernel g = 1 and a positive weight.

    The driving neuron spikes independently at every step with probability
    ``floor``.  The driven neuron's accumulated input is ``weight`` times the
    number u of driving spikes since its own last spike (that step included),
    and it spikes with probability phi(u) = min(1, floor + gain weight u).  u
    is a Markov chain on 0 .. K, K being the first count with phi = 1: from u
    it moves to (0 if the neuron spikes, else u) plus 1 if the driver spikes.
    The rate is the stationary average of phi(u)."""
    if not 0.0 < floor <= 1.0:
        raise ValueError("the floor must lie above 0 and at most 1")
    slope = gain * weight
    if slope <= 0.0:
        return floor
    top = math.ceil((1.0 - floor) / slope) + 1
    phi = np.minimum(1.0, floor + slope * np.arange(top + 1))
    p = np.zeros((top + 1, top + 1))
    for u in range(top + 1):
        for spikes, ps in ((1, phi[u]), (0, 1.0 - phi[u])):
            base = 0 if spikes else u
            for drive, pd in ((1, floor), (0, 1.0 - floor)):
                p[u, min(base + drive, top)] += ps * pd
    # stationary distribution: pi P = pi, sum pi = 1
    a = np.vstack([p.T - np.eye(top + 1), np.ones(top + 1)])
    b = np.zeros(top + 2)
    b[-1] = 1.0
    pi = np.linalg.lstsq(a, b, rcond=None)[0]
    return float(pi @ phi)


def spike_interval_covariance_bound(n: int, floor: float) -> float:
    """Upper bound on the absolute covariance of two successive inter-spike
    intervals of a neuron, (3 / delta^2) N (1 - delta)^sqrt(N) (Galves and
    Löcherbach 2013, Theorem 3).  Stated for N neurons whose 0/1 synaptic
    weights form a directed random graph with link probability (1 + theta / N) / N,
    a spiking function with lower bound delta, and graphs in a 'good' set
    whose complement has probability at most exp(2 theta) / sqrt(N)."""
    return float(3.0 / floor**2 * n * (1.0 - floor) ** math.sqrt(n))
