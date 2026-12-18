"""Results for bubbles and crashes with sequential awareness (D. Abreu and
M. K. Brunnermeier, 'Bubbles and crashes', LSE Financial Markets Group
Discussion Paper 401 (February 2002); Econometrica 71(1), 173-204 (2003);
PM-518).

From t = 0 the price grows as p_t = e^{g t}; from a random time t0 ~ Exp(lam)
only the fraction 1 - beta(t - t0) is fundamental, with
beta(tau) = 1 - e^{-(g - r) tau}.  Arbitrageurs become aware of the
mispricing uniformly over the window [t0, t0 + eta]; the bubble bursts when
the mass that has sold out exceeds kappa, or at t0 + tau_bar (its largest
size beta_bar = beta(tau_bar)) for exogenous reasons.

Proposition 2: if lam / (1 - e^{-lam eta kappa}) <= (g - r) / beta_bar, every
arbitrageur sells tau_1 = tau_bar - (1 / lam) ln((g - r) / (g - r - lam
beta_bar)) after becoming aware, and the bubble bursts at t0 + tau_bar.
Proposition 3: otherwise those aware at t_i >= eta kappa sell
tau* = beta^{-1}((g - r) (1 - e^{-lam eta kappa}) / lam) - eta kappa after,
the others at eta kappa + tau*, and the bubble bursts at t0 + eta kappa +
tau* with size beta* = (g - r) (1 - e^{-lam eta kappa}) / lam.
"""

from __future__ import annotations

import math

__all__ = ["ab_backward_iteration", "ab_beta", "ab_beta_inverse", "ab_equilibrium", "ab_hazard"]


def ab_beta(tau: float, g: float, r: float) -> float:
    """The bubble's share of the price tau after t0 (fundamentals growing at r)."""
    return 1.0 - math.exp(-(g - r) * tau)


def ab_beta_inverse(b: float, g: float, r: float) -> float:
    """The time after t0 at which the bubble is the fraction b of the price."""
    if not 0 <= b < 1:
        raise ValueError("a bubble share is in [0, 1)")
    return -math.log(1.0 - b) / (g - r)


def ab_hazard(tau: float, lam: float, horizon: float) -> float:
    """Fig. 3: the hazard rate, tau after an arbitrageur became aware, that a
    bubble which bursts exactly ``horizon`` after t0 bursts now:
    lam / (1 - e^{-lam (horizon - tau)}) (for horizon - tau within the window)."""
    if tau >= horizon:
        return math.inf
    return lam / (1.0 - math.exp(-lam * (horizon - tau)))


def _wait(horizon: float, lam: float, g: float, r: float) -> float:
    """Best response when the bubble bursts ``horizon`` after t0: ride until
    the hazard reaches (g - r) / beta(horizon)."""
    b = ab_beta(horizon, g, r)
    if g - r <= lam * b:
        return 0.0
    return horizon - math.log((g - r) / (g - r - lam * b)) / lam


def ab_equilibrium(lam: float, eta: float, kappa: float, g: float, r: float, tau_bar: float) -> dict[str, float | str]:
    """The unique trading equilibrium of Propositions 2 and 3: the regime,
    the wait after awareness, the bursting time after t0 and the bubble's
    share of the pre-crash price at the crash."""
    if not (lam > 0 and eta > 0 and 0 < kappa < 1 and g > r and tau_bar > 0):
        raise ValueError("need lam, eta, tau_bar > 0, 0 < kappa < 1 and g > r")
    beta_bar = ab_beta(tau_bar, g, r)
    h = lam / (1.0 - math.exp(-lam * eta * kappa))
    if h <= (g - r) / beta_bar:
        return {"regime": "exogenous", "wait": tau_bar - math.log((g - r) / (g - r - lam * beta_bar)) / lam,
                "burst_after_t0": tau_bar, "bubble_at_burst": beta_bar, "hazard": h}
    b_star = (g - r) / h
    if b_star >= 1:
        raise ValueError("the bubble at the crash would be the whole price: lam is too small for g - r")
    wait = ab_beta_inverse(b_star, g, r) - eta * kappa
    if wait < 0:
        raise ValueError("the source assumes arbitrageurs do not sell before they become aware (tau* >= 0)")
    return {"regime": "endogenous", "wait": wait, "burst_after_t0": eta * kappa + wait, "bubble_at_burst": b_star,
            "hazard": h}


def ab_backward_iteration(lam: float, eta: float, kappa: float, g: float, r: float, tau_bar: float,
                          rounds: int = 200) -> list[float]:
    """Sec. 5: tau_1, tau_2, ...: the best wait when the bubble bursts at
    t0 + tau_bar, then at t0 + eta kappa + tau_1 (if earlier), and so on.
    It stays at tau_1 in the exogenous case and falls towards tau* otherwise.
    Each step uses the hazard of :func:`ab_hazard`, exact while the
    bursting time less the wait is within the awareness window eta."""
    horizon = tau_bar
    out: list[float] = []
    for _ in range(rounds):
        tau = _wait(horizon, lam, g, r)
        out.append(tau)
        horizon = min(tau_bar, eta * kappa + tau)
    return out
