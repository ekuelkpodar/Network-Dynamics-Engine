"""Analytic results for the leaky competing accumulator of PM-327
(M. Usher and J. L. McClelland, Psychological Review 108 (2001) 550-592).

The two-alternative model collapses onto the difference variable
x = x1 - x2, which follows the Ornstein-Uhlenbeck process of Eq. 6 with
net leakage K = k - beta and drift nu = rho1 - rho2.  The functions below
are the source's Eqs. 6-10.

A note on the noise, because the source uses one symbol for two things.
Equations 1-5 give every accumulator its own Gaussian noise of standard
deviation ``sigma``, so the difference of two of them carries noise of
standard deviation ``sigma * sqrt(2)``.  The functions here take the
per-accumulator noise, which is the reading under which Eq. 8 holds
exactly: simulations of Eq. 3 match ``lca_spread`` to within their
sampling error.  Read instead with the noise of the difference variable,
as the text below Eq. 6 suggests, Eq. 8 would be too large by a factor
sqrt(2) -- and the source's own K = 0 statement that SD(t) = sigma
sqrt(t) is the one written in that other reading, since the K -> 0 limit
of Eq. 8 is sigma sqrt(2 t).
"""

from __future__ import annotations

import math


def lca_net_leak(leak: float, inhibition: float) -> float:
    """Net leakage K = k - beta of the difference variable (Eq. 6)."""
    return leak - inhibition


def lca_mean(drift: float, net_leak: float, t: float) -> float:
    """Mean of the difference variable at time t (Eq. 8, first line)."""
    if t < 0:
        raise ValueError("the time must not be negative")
    if net_leak == 0:  # the diffusion limit, where the mean grows without bound
        return drift * t
    return drift / net_leak * (1.0 - math.exp(-net_leak * t))


def lca_spread(sigma: float, net_leak: float, t: float) -> float:
    """Standard deviation of the difference variable at time t (Eq. 8)."""
    if sigma <= 0:
        raise ValueError("the noise must be positive")
    if t < 0:
        raise ValueError("the time must not be negative")
    if net_leak == 0:  # the diffusion limit: the spread grows as the square root of time
        return sigma * math.sqrt(2.0 * t)
    return sigma / math.sqrt(net_leak) * math.sqrt(1.0 - math.exp(-2.0 * net_leak * t))


def lca_dprime(drift: float, sigma: float, net_leak: float, t: float) -> float:
    """Time-accuracy function d'(t) of the difference variable (Eqs. 7-9)."""
    spread = lca_spread(sigma, net_leak, t)
    if spread == 0:
        return 0.0
    return 2.0 * lca_mean(drift, net_leak, t) / spread


def lca_asymptotic_dprime(drift: float, sigma: float, net_leak: float) -> float:
    """Asymptotic d' of Eq. 10, which is finite only for a positive net leak."""
    if net_leak <= 0:
        raise ValueError("d' grows without bound unless the net leak is positive")
    if sigma <= 0:
        raise ValueError("the noise must be positive")
    return 2.0 * drift / sigma * math.sqrt(1.0 / net_leak)


def lca_accuracy(drift: float, sigma: float, net_leak: float, t: float) -> float:
    """Probability that the difference variable is positive at time t.

    Appendix B reads the choice accuracy off the Gaussian distribution of
    Eq. 8, which is what the error function below does.
    """
    spread = lca_spread(sigma, net_leak, t)
    if spread == 0:
        return 1.0 if lca_mean(drift, net_leak, t) > 0 else 0.5
    return 0.5 * (1.0 + math.erf(lca_mean(drift, net_leak, t) / (spread * math.sqrt(2.0))))


def lca_steady_activation(rho: float, leak: float, inhibition: float, alternatives: int) -> float:
    """Activation each unit settles at when every unit receives ``rho``.

    With equal inputs Eq. 3 is solved by x = rho / (k + (N - 1) beta); for
    a single unit this is the rho / lambda of Section 2 (Eq. 1).
    """
    if alternatives < 1:
        raise ValueError("there must be at least one accumulator")
    denom = leak + (alternatives - 1) * inhibition
    if denom <= 0:
        raise ValueError("the activations run away unless k + (N - 1) beta is positive")
    return rho / denom
