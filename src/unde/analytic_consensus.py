"""Exact results for randomized gossip averaging (PM-235), the distributed
subgradient method (PM-290) and the expressed-private opinion model (PM-268).
The functions are re-exported by :mod:`unde.analytic`.

Sources: Boyd, Ghosh, Prabhakar and Shah, 'Randomized Gossip Algorithms',
IEEE Trans. Inf. Theory 52, 2508 (2006); Nedic and Ozdaglar, 'Distributed
Subgradient Methods for Multi-agent Optimization' (authors' manuscript of
October 29, 2007; IEEE Trans. Autom. Control 54, 48 (2009)); Ye, Qin, Govaert,
Anderson and Cao, 'An Influence Network Model to Study Discrepancies in
Expressed and Private Opinions' (arXiv:1806.11236v3; Automatica 107, 371
(2019)).  Each function names the equation it implements.  All work on dense
arrays and are meant for small cases.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]

__all__ = [
    "expressed_private_asch", "expressed_private_kappa", "expressed_private_limit",
    "expressed_private_matrices",
    "gossip_averaging_time_bounds", "gossip_mean_matrix", "gossip_second_eigenvalue",
    "subgradient_cost_bound", "subgradient_disagreement_bound", "subgradient_transition_constant",
]


# ------------------------------------------------------------- PM-235
def gossip_mean_matrix(p: Any) -> Floats:
    """The mean of the random averaging matrices of the asynchronous gossip
    algorithm A(P) (Boyd et al., Eqs. 7 and 25):
    W = I - D / (2n) + (P + P^T) / (2n) with D_i = sum_j (P_ij + P_ji).
    ``p`` is the n x n matrix of contact probabilities; its diagonal cancels.
    The expected values after k clock ticks are W^k x(0) (Eqs. 9 and 35)."""
    from .engines.e3_consensus import mean_gossip_matrix

    return mean_gossip_matrix(p)


def gossip_second_eigenvalue(p: Any) -> float:
    """lambda_2(W), the second largest eigenvalue of :func:`gossip_mean_matrix`.
    The mean squared deviation from the average falls at least by this factor
    per clock tick (Eq. 30)."""
    from .engines.e3_consensus import second_eigenvalue

    return second_eigenvalue(p)


def gossip_averaging_time_bounds(second_eigenvalue: float, epsilon: float) -> tuple[float, float]:
    """Lower and upper bound on the epsilon-averaging time in clock ticks
    (Boyd et al., Theorem 3, Eqs. 5 and 6):
    0.5 log(1/epsilon) / log(1/lambda_2) <= T_ave <= 3 log(1/epsilon) / log(1/lambda_2)."""
    if not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon must lie strictly between 0 and 1")
    if not 0.0 < second_eigenvalue < 1.0:
        raise ValueError("the second eigenvalue must lie strictly between 0 and 1")
    unit = math.log(1.0 / epsilon) / math.log(1.0 / second_eigenvalue)
    return 0.5 * unit, 3.0 * unit


# ------------------------------------------------------------- PM-290
def subgradient_transition_constant(m: int, eta: float, interval: int = 1) -> float:
    """C_1 of Nedic and Ozdaglar's Proposition 3:
    1 + m / (1 - (1 - eta^B0)^(1/B0)) x (1 + eta^-B0) / (1 - eta^B0), B0 = (m - 1) B.
    ``eta`` is the smallest positive weight and ``interval`` the bound B on the
    time between two exchanges over a link (1 on a fixed network).  Infinite
    when the powers of eta underflow."""
    b0 = (m - 1) * interval
    if m < 2 or not 0.0 < eta < 1.0:
        raise ValueError("needs at least two agents and a weight bound strictly between 0 and 1")
    power = eta ** b0
    if power == 0.0:
        return math.inf
    # 1 - (1 - power)^(1/b0), without cancellation for a small power
    gap = -math.expm1(math.log1p(-power) / b0)
    if gap == 0.0:
        return math.inf
    return 1.0 + m / gap * (1.0 + 1.0 / power) / (1.0 - power)


def subgradient_disagreement_bound(alpha: float, bound: float, m: int, eta: float,
                                   interval: int = 1) -> float:
    """Proposition 3(a): every estimate stays within 2 alpha L C_1 of the mean
    estimate y(k), for all k, when the estimates start within alpha L of 0.
    ``bound`` is L, the bound on the subgradients."""
    return 2.0 * alpha * bound * subgradient_transition_constant(m, eta, interval)


def subgradient_cost_bound(k: int, alpha: float, bound: float, m: int, eta: float, distance: float,
                           interval: int = 1) -> float:
    """Proposition 3(b): the cost at the time average of the mean estimates
    over rounds 0 .. k - 1 exceeds the least cost by at most
    m dist^2 / (2 alpha k) + alpha L^2 C / 2, C = 1 + 8 m C_1.
    ``distance`` is the distance of the mean starting estimate from the set of
    minimisers."""
    c = 1.0 + 8.0 * m * subgradient_transition_constant(m, eta, interval)
    return m * distance ** 2 / (2.0 * alpha * k) + alpha * bound ** 2 * c / 2.0


# ------------------------------------------------------------- PM-268
def expressed_private_matrices(w: Any, susceptibility: Any, resilience: Any, m: Any) -> tuple[Floats, Floats]:
    """The matrices (R, S) of Ye et al.'s Theorem 1:
    S = (I - P22)^-1 P21 and R = (I - (P11 + P12 S))^-1 (I - Lambda), where
    P11 = Lambda (Wd + Wo Phi), P12 = Lambda Wo (I - Phi) M, P21 = Phi and
    P22 = (I - Phi) M (Eq. 5); Wd is the diagonal of the influence matrix
    ``w`` and Wo the rest, ``m`` the matrix of the public opinion.  Under the
    source's Assumption 1 both are positive and row-stochastic."""
    w = np.asarray(w, np.float64)
    n = w.shape[0]
    lam = np.diag(np.broadcast_to(np.asarray(susceptibility, np.float64), (n,)))
    phi = np.diag(np.broadcast_to(np.asarray(resilience, np.float64), (n,)))
    mm = np.asarray(m, np.float64)
    eye = np.eye(n)
    diagonal = np.diag(np.diag(w))
    rest = w - diagonal
    p11 = lam @ (diagonal + rest @ phi)
    p12 = lam @ rest @ (eye - phi) @ mm
    s = np.linalg.solve(eye - (eye - phi) @ mm, phi)
    r = np.linalg.solve(eye - (p11 + p12 @ s), eye - lam)
    return r, s


def expressed_private_limit(w: Any, susceptibility: Any, resilience: Any, m: Any,
                            initial: Any) -> tuple[Floats, Floats]:
    """The limits (y*, yhat*) of private and expressed opinions (Ye et al.,
    Theorem 1, Eqs. 7 and 8): y* = R y(0) and yhat* = S y*, with the matrices
    of :func:`expressed_private_matrices`."""
    r, s = expressed_private_matrices(w, susceptibility, resilience, m)
    private = r @ np.asarray(initial, np.float64)
    return private, s @ private


def expressed_private_kappa(resilience: Any) -> float:
    """kappa(phi) = 1 - (phi_min / phi_max)(1 - phi_max) of Ye et al.'s
    Corollary 2: with the global public opinion, the spread of the final
    expressed opinions divided by kappa is at most the spread of the final
    private opinions (Eq. 10)."""
    phi = np.asarray(resilience, np.float64)
    return float(1.0 - phi.min() / phi.max() * (1.0 - phi.max()))


def expressed_private_asch(susceptibility: float, resilience: float, self_weight: float,
                           n: int) -> tuple[float, float]:
    """Final private and expressed belief of the one test individual who
    starts at 1 among n - 1 confederates fixed at 0 (Ye et al., Sec. 4.2, Eqs. 13 and 14):
    y* = (1 - lam) / (1 - lam w11) and yhat* = n phi / (n - 1 + phi) y*, with
    the public opinion the mean of all n expressed beliefs."""
    private = (1.0 - susceptibility) / (1.0 - susceptibility * self_weight)
    return private, n * resilience / (n - 1.0 + resilience) * private
