"""Closed-form and exact results for three models: the Bouchaud trap model
(PM-286), the Jain-Krishna autocatalytic network (PM-210) and the Tangled
Nature model (PM-209).  The functions are re-exported by :mod:`unde.analytic`.

Each function says whether its result is exact, a formula of the source, or
a limit law that is not in the source.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import integrate, special

Floats = NDArray[np.float64]

__all__ = [
    "catalytic_random_graph_links", "catalytic_set_probability", "catalytic_time_scales",
    "tangled_reproduction_probability", "tangled_single_position_population",
    "trap_equilibrium_weights", "trap_lifetime_share", "trap_occupation_prefactor",
    "trap_persistence", "trap_stay_probability",
]


# ------------------------------------------------------------ trap model
def trap_stay_probability(t: float, x: float, tau0: float = 1.0) -> float:
    """Probability that a system placed in a trap drawn from the lifetime
    density x τ0^x τ^-(1+x) (τ >= τ0) has not left it by time ``t``.

    Exact: the average of exp(-t/τ) over the density, which is
    x (τ0/t)^x γ(x, t/τ0) with γ the lower incomplete gamma function.  Own
    calculation from the source's Eq. (2) and exponential stays."""
    if t <= 0.0:
        return 1.0
    z = t / tau0
    return float(x * z ** (-x) * special.gammainc(x, z) * special.gamma(x))


def trap_persistence(t: float, t_w: float, x: float) -> float:
    """Probability that the trap occupied at the waiting time ``t_w`` is still
    occupied a time ``t`` later, for 0 < x < 1 and τ0 << t_w << τ0 S^(1/x):
    1 - I_z(1 - x, x) with z = t / (t + t_w) and I the regularised incomplete
    beta function.

    A limit law (the Dynkin-Lamperti theorem for renewal processes whose
    waiting times have a tail of exponent x), not in the source.  It depends
    on t / t_w only, as the source states for its m(t, t_w); for t << t_w it
    is 1 - sin(πx) / (π (1 - x)) (t / t_w)^(1 - x), the stretched form of the
    source's Eq. (11), and for t >> t_w it falls as (t / t_w)^-x.  It is not
    the source's m(t), whose decay exponent γ involves a probability p that
    this process does not have."""
    if not 0.0 < x < 1.0:
        raise ValueError("the limit law holds for 0 < x < 1")
    return float(1.0 - special.betainc(1.0 - x, x, t / (t + t_w)))


def trap_occupation_prefactor(x: float) -> dict[str, float]:
    """The constant c in P(τ, t_w) ≈ c t_w^(x-1) τ^-x, the probability density
    of the lifetime τ of the trap occupied at time t_w, for τ0 << τ << t_w
    (the source's Eq. 8 for small τ / t_w).

    ``exact``: sin(πx) / (π Γ(x)), from the renewal theorem for infinite-mean
    waiting times (not in the source).  ``step``: 1 - x, what the source's
    'simple step' for its function r(u) gives once Eq. (8) is normalised (the
    source prints the reciprocal, A = 1 / (1 - x), as the factor)."""
    if not 0.0 < x < 1.0:
        raise ValueError("defined for 0 < x < 1")
    return {"exact": math.sin(math.pi * x) / (math.pi * special.gamma(x)), "step": 1.0 - x}


def trap_lifetime_share(ratio: float, x: float) -> float:
    """Probability that the trap occupied at time t_w has a lifetime of at most
    ``ratio`` x t_w, for 0 < x < 1 and τ0 << t_w << τ0 S^(1/x).

    A limit law, not in the source: the density of u = τ / t_w is
    sin(πx) / (π Γ(x)) u^-(1+x) ∫_0^1 v^(x-1) exp(-(1 - v) / u) dv, from the
    renewal density of the departures and exponential stays.  For small u it
    is c u^-x with the exact c of :func:`trap_occupation_prefactor`, the form
    of the source's Eq. (8)."""
    if not 0.0 < x < 1.0:
        raise ValueError("the limit law holds for 0 < x < 1")
    c = math.sin(math.pi * x) / (math.pi * special.gamma(x))

    def density(u: float) -> float:
        # inner = ∫_0^1 v^(x-1) exp(-(1-v)/u) dv
        if u > 0.02:  # the v^(x-1) singularity is handled by the weight
            inner, _ = integrate.quad(lambda v: math.exp(-(1.0 - v) / u), 0.0, 1.0,
                                      weight="alg", wvar=(x - 1.0, 0.0))
        else:  # sharply peaked at v = 1: v = 1 - u z, the part beyond z = 50 is below e^-50
            inner, _ = integrate.quad(lambda z: (1.0 - u * z) ** (x - 1.0) * math.exp(-z), 0.0, 50.0)
            inner *= u
        return float(c * u ** (-1.0 - x) * inner)

    # substitute u = w^(1/(1-x)) to remove the u^-x singularity at 0
    k = 1.0 / (1.0 - x)
    top = min(ratio, 1.0) ** (1.0 - x)
    total, _ = integrate.quad(lambda w: density(w ** k) * k * w ** (k - 1.0) if w > 0.0 else c * k,
                              0.0, top, points=[0.02 ** (1.0 - x)] if top > 0.02 ** (1.0 - x) else None,
                              limit=200)
    if ratio > 1.0:  # the tail in the logarithm of u, where the density falls as u^-(1+x)
        tail, _ = integrate.quad(lambda y: density(math.exp(y)) * math.exp(y), 0.0, math.log(ratio),
                                 limit=200)
        total += tail
    return float(total)


def trap_equilibrium_weights(lifetimes: ArrayLike) -> Floats:
    """Share of time a system spends in each of a finite set of traps in the
    long run: proportional to the trap's lifetime.

    Exact for the hopping process (a hop goes to any other trap with equal
    probability, so all traps are visited equally often); the source's
    'ergodic result', the Boltzmann weight."""
    tau = np.asarray(lifetimes, np.float64)
    return np.asarray(tau / tau.sum(), np.float64)


# ---------------------------------------------------- autocatalytic network
def catalytic_random_graph_links(s: int, m: float) -> dict[str, float]:
    """Mean and variance of the number of links of the random graph of the
    Jain-Krishna model: s (s - 1) possible links, each present with
    probability p = m / (s - 1).

    Exact for the initial graph and, when the replaced species is picked at
    random among all (the source's 'random run'), for the graph after any
    number of updates, since an update then redraws links with the same
    probability whatever the graph."""
    p = m / (s - 1)
    return {"mean": m * s, "variance": s * (s - 1) * p * (1.0 - p)}


def catalytic_set_probability(s: int, mean_links: float) -> float:
    """Probability that a random graph of s species with ``mean_links`` links
    per node on average is as a whole an autocatalytic set (every species has
    a catalyst): [1 - (1 - m*/(s - 1))^(s - 1)]^s.  Formula of the source
    (Jain and Krishna 1998, last page)."""
    return float((1.0 - (1.0 - mean_links / (s - 1)) ** (s - 1)) ** s)


def catalytic_time_scales(s: int, m: float) -> dict[str, float]:
    """The source's order-of-magnitude time scales, in graph updates: the
    arrival of the first autocatalytic set, τ_a ~ s / m^2, and the growth of
    the dominant set, τ_g ~ s / m (Jain and Krishna 1998; stated with '~',
    without prefactors)."""
    return {"arrival": s / m ** 2, "growth": s / m}


# ----------------------------------------------------------- tangled nature
def tangled_reproduction_probability(h: float) -> float:
    """p_off = exp(H) / (1 + exp(H)) (Christensen et al. 2002, Eq. 3)."""
    return float(1.0 / (1.0 + math.exp(-h)))


def tangled_single_position_population(mu: float, p_kill: float) -> float:
    """Population at which reproduction balances removal when all individuals
    share one genome and there are no mutations:
    N* = ln((1 - p_kill) / p_kill) / μ (Christensen et al. 2002, 'Initiation').
    It is where p_off(-μN) = p_kill; the stochastic population fluctuates
    around it."""
    return float(math.log((1.0 - p_kill) / p_kill) / mu)
