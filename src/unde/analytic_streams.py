"""Closed-form results for two competing SIS contagions (PM-011).  The
functions are re-exported by :mod:`unde.analytic`.

All of them are results of Prakash, Beutel, Rosenfeld and Faloutsos, 'Winner
takes all: competing viruses or ideas on fair-play networks' (WWW 2012), for
its mean-field equations (its Eqs. 3 and 4); they are not exact for the
stochastic process on a finite network, in which every contagion dies out in
the end.
"""

from __future__ import annotations

from .substrates import StaticGraph, metrics

__all__ = ["competing_sis_clique_level", "competing_sis_outcome", "competing_sis_strengths"]


def competing_sis_strengths(graph: StaticGraph, beta1: float, beta2: float, mu1: float,
                            mu2: float) -> tuple[float, float]:
    """Strengths of the two contagions, sigma_k = lambda beta_k / mu_k, with
    lambda the largest eigenvalue of the adjacency matrix (the source's
    Table 1; its delta_k is ``mu_k`` here)."""
    if mu1 <= 0 or mu2 <= 0:
        raise ValueError("the recovery rates must be positive")
    lam = metrics.spectral_radius(graph)
    return lam * beta1 / mu1, lam * beta2 / mu2


def competing_sis_outcome(sigma1: float, sigma2: float) -> str:
    """Which fixed point of the mean-field equations is stable (the source's
    Theorem 3): ``"none"`` (both die out) if both strengths are below 1,
    ``"first"`` if sigma1 > 1 and sigma1 > sigma2, ``"second"`` if sigma2 > 1
    and sigma2 > sigma1.  ``"undetermined"`` where the theorem says nothing:
    equal strengths, or the larger strength exactly 1."""
    if sigma1 < 1 and sigma2 < 1:
        return "none"
    if sigma1 > 1 and sigma1 > sigma2:
        return "first"
    if sigma2 > 1 and sigma2 > sigma1:
        return "second"
    return "undetermined"


def competing_sis_clique_level(n: int, beta: float, mu: float) -> float:
    """Number of nodes the surviving contagion holds at its fixed point on a
    clique of ``n`` nodes: n - mu / beta (the source's Sec. 4.2, from
    dI/dt = beta (n - I) I - mu I).  The value is 0 when beta n <= mu."""
    if beta <= 0:
        return 0.0
    return max(0.0, n - mu / beta)
