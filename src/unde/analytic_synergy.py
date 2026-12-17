"""Results for SIR epidemics with synergy (PM-384, Pérez-Reche, Ludlam,
Taraskin, Gilligan, 'Synergy in spreading processes: from exploitative to
explorative foraging strategies', Phys. Rev. Lett. 106, 218701 (2011)).

* :func:`synergy_transmissibility`: T_n = 1 - exp(-tau max(0, alpha + n beta)),
  the chance that a donor passes infection to a recipient over its whole
  infectious period while the neighbourhood stays fixed (Eq. E3, F3);
* :func:`synergy_threshold_donor` and :func:`synergy_threshold_recipient`:
  the invasion threshold alpha_c(beta) of the simple model of Appendix F,
  which neglects correlations between transmissibilities (Eq. F1 to F5 and
  F11 to F13), solved numerically; at beta = 0 both give
  alpha_c = ln(1 / (1 - T_c)) / tau, ln 2 for the square lattice.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from scipy.optimize import brentq

__all__ = ["synergy_donor_weights", "synergy_threshold_donor", "synergy_threshold_recipient",
           "synergy_transmissibility"]


def synergy_transmissibility(alpha: float, beta: float, n: int, tau: float = 1.0) -> float:
    """T_n = 1 - exp(-tau (alpha + n beta)) when alpha + n beta > 0, else 0 (Eq. F3)."""
    lam = alpha + n * beta
    return 1.0 - math.exp(-tau * lam) if lam > 0.0 else 0.0


def synergy_donor_weights(p: float) -> tuple[float, float, float]:
    """(p1, p2, p3) of Eq. F4: the chance that a donor on the square lattice is
    linked to n = 1, 2, 3 infected hosts, given at least one, when each of its
    three other links is a bond with probability p (3/7, 3/7, 1/7 at p = 1/2)."""
    z = 1.0 - (1.0 - p) ** 3
    return 3 * p * (1 - p) ** 2 / z, 3 * p * p * (1 - p) / z, p ** 3 / z


def _solve(mean_t: Callable[[float], float], t_c: float) -> float:
    def f(a: float) -> float:
        return mean_t(a) - t_c

    if f(0.0) >= 0:
        return 0.0
    hi = 1.0
    while f(hi) < 0:
        hi *= 2.0
        if hi > 1e9:
            return math.inf
    return float(brentq(f, 0.0, hi, xtol=1e-13))


def synergy_threshold_donor(beta: float, t_c: float = 0.5, tau: float = 1.0) -> float:
    """alpha_c for donor synergy in the simple model (Eq. F2 to F5): the alpha at
    which sum_n p_n(T_c) T_n = T_c, n = 1, 2, 3; 0 when every alpha > 0 invades,
    ``inf`` when none does."""
    p = synergy_donor_weights(t_c)
    return _solve(lambda a: sum(w * synergy_transmissibility(a, beta, n, tau)
                                for n, w in zip((1, 2, 3), p, strict=True)), t_c)


def synergy_threshold_recipient(beta: float, t: float, t_c: float = 0.5, tau: float = 1.0) -> float:
    """alpha_c for recipient synergy in the simple model (Eq. F11 to F13): the
    alpha at which sum_n q_n T_n = T_c, n = 0..3 other infected neighbours of the
    recipient, q_n binomial with parameter ``t`` (the model's free parameter)."""
    q = [math.comb(3, n) * t ** n * (1 - t) ** (3 - n) for n in range(4)]
    return _solve(lambda a: sum(w * synergy_transmissibility(a, beta, n, tau)
                                for n, w in enumerate(q)), t_c)
