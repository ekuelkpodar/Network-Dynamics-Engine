"""Closed-form results for non-Markovian contagion (PM-010), the traffic-driven
epidemic (PM-101) and multi-strain cross-immunity (PM-266).  The functions are re-exported by
:mod:`unde.analytic`.

Each function states the assumption under which its result holds.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad

__all__ = [
    "renewal_attempt_probability", "renewal_attempts_per_infection",
    "renewal_mean_time_before_attempt", "sis_restart_complete_graph_prevalence",
    "strain_endemic_state", "strain_wave_speed", "traffic_epidemic_betweenness",
    "traffic_epidemic_threshold", "weibull_scale",
]


def weibull_scale(rate: float, shape: float) -> float:
    """Scale b of the Weibull distribution with the given shape and mean
    1 / rate: b = 1 / (rate Gamma(1 + 1/shape))."""
    return 1.0 / (rate * math.gamma(1.0 + 1.0 / shape))


def renewal_attempt_probability(beta: float, alpha: float, delta: float = 1.0) -> float:
    """Probability that a Weibull waiting time T (shape ``alpha``, mean
    1 / ``beta``) ends before an independent exponential curing time with rate
    ``delta``: p = E[exp(-delta T)].  Exact (numerical integration); for
    alpha = 1 it is beta / (beta + delta)."""
    scale = weibull_scale(beta, alpha)
    # with u = (t / b)^alpha the Weibull density becomes exp(-u)
    value, _ = quad(lambda u: math.exp(-u - delta * scale * u ** (1.0 / alpha)), 0.0, math.inf,
                    epsabs=1e-13, epsrel=1e-12, limit=400)
    return float(value)


def renewal_attempts_per_infection(beta: float, alpha: float, delta: float = 1.0) -> float:
    """Mean number of infection attempts that an infected node makes on one
    link before it is cured: p / (1 - p) with p from
    :func:`renewal_attempt_probability`.  Exact for the renewal process of
    PM-010 (own derivation: because the curing time is exponential, each
    further attempt comes before the cure with the same probability p).  For
    alpha = 1 it is beta / delta, the effective infection rate."""
    p = renewal_attempt_probability(beta, alpha, delta)
    return p / (1.0 - p)


def renewal_mean_time_before_attempt(beta: float, alpha: float, delta: float = 1.0) -> float:
    """Mean of the waiting times that end in an infection attempt (those that
    are shorter than the remaining time to the cure): E[T exp(-delta T)] / p.
    These are the times whose distribution the source shows in its Fig. 4.
    Exact (numerical integration, own derivation); for alpha = 1 it is
    1 / (beta + delta)."""
    scale = weibull_scale(beta, alpha)
    value, _ = quad(lambda u: scale * u ** (1.0 / alpha) * math.exp(-u - delta * scale * u ** (1.0 / alpha)),
                    0.0, math.inf, epsabs=1e-13, epsrel=1e-12, limit=400)
    return float(value) / renewal_attempt_probability(beta, alpha, delta)


def sis_restart_complete_graph_prevalence(n: int, beta: float, delta: float = 1.0) -> float:
    """Long-run share of infected nodes of the Markovian SIS process (PM-010
    with alpha = 1) on the complete graph of ``n`` nodes when the last infected
    node is re-infected at the moment it is cured.

    The number k of infected nodes is then a birth-death chain on 1 ... n with
    rate beta k (n - k) upwards and delta k downwards (no step down from 1), so
    its stationary probabilities satisfy pi_(k+1) / pi_k = beta k (n - k) / (delta (k + 1)).
    Exact; own derivation."""
    if n < 1:
        raise ValueError("the graph needs at least one node")
    log_pi = np.zeros(n)
    for k in range(1, n):
        log_pi[k] = log_pi[k - 1] + math.log(beta * k * (n - k)) - math.log(delta * (k + 1))
    pi = np.exp(log_pi - log_pi.max())
    pi /= pi.sum()
    return float(np.arange(1, n + 1) @ pi / n)


def strain_wave_speed(beta: float, nu: float, mu: float, m: float) -> float:
    """C_min of Gog and Grenfell (2002), appendix: the smallest speed, in
    strains per unit of time, of the travelling solutions of the multi-strain
    equations linearised about a fully susceptible population,
    min over lambda of [beta - nu - mu + 2 m (cosh(lambda) - 1)] / lambda.  The
    source proposes it as the speed of drift along a line of strains when
    cross-immunity is narrow (its 'linear conjecture'); it is an upper bound."""
    from .engines.e4_strains import strain_wave_speed as speed

    return speed(beta, nu, mu, m)


def strain_endemic_state(beta: float, nu: float, mu: float) -> tuple[float, float]:
    """Steady state (S, I) of a single strain on its own in the multi-strain
    model: S = (nu + mu) / beta, I = mu (1 - S) / (beta S) when beta > nu + mu,
    else (1, 0).  Own derivation from the source's Eqs. 1-2."""
    from .engines.e4_strains import strain_endemic_state as state

    return state(beta, nu, mu)


def traffic_epidemic_betweenness(graph: Any) -> NDArray[np.float64]:
    """For every node, the expected number of times that one packet arrives at
    it, when the packet has a uniformly random origin and a different uniformly
    random destination and takes at every hop one of the neighbours closer to
    the destination with equal probability (the shortest-path routing of
    PM-101).  The flow times N times this number is the mean number of packets
    a node receives per time step.  It stands for the betweenness b of Meloni,
    Arenas and Moreno (2009), who define it as 'the fraction of paths
    traversing a node' without a formula; arrivals at the destination are
    counted.  Exact for a connected undirected network."""
    from .analytic import routing_sending_shares

    # a node sends what it creates or relays and receives what it relays or is
    # sent as destination; it creates and is the destination of the same share
    return routing_sending_shares(graph)


def traffic_epidemic_threshold(graph: Any, flow: float) -> float:
    """Infection probability above which the traffic-driven epidemic persists
    according to Meloni, Arenas and Moreno (2009), Eq. (8):
    beta_c = <b> / (<b^2> flow N), with b from
    :func:`traffic_epidemic_betweenness`.  A mean-field estimate (it treats the
    network as uncorrelated and the flow between two nodes as a product of
    their betweennesses), not an exact threshold."""
    b = traffic_epidemic_betweenness(graph)
    return float(b.mean() / ((b**2).mean() * flow * graph.n_nodes))
