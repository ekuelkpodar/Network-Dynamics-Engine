"""Closed forms for selfish mining (I. Eyal and E. G. Sirer, 'Majority is not
enough: Bitcoin mining is vulnerable', arXiv 1311.0243, the authors' Financial
Cryptography 2014 paper; results for PM-428).

The pool has the share ``alpha`` of the mining power; ``gamma`` is the share of
honest miners that mine on the pool's block when two branches of length one
compete.  The state is the pool's lead; state 0' is the tie of two public
branches of length one (Sec. 4, Fig. 1).
"""

from __future__ import annotations

__all__ = ["sm_relative_revenue", "sm_revenue_rates", "sm_state_probabilities", "sm_threshold"]


def _check(alpha: float) -> None:
    if not 0.0 <= alpha <= 0.5:
        raise ValueError("alpha must be in [0, 1/2]: the analysis of Sec. 4 holds only there")


def sm_state_probabilities(alpha: float, k_max: int = 50) -> dict[str, float]:
    """Stationary probabilities of Eqs. (2)-(5): keys ``"0"``, ``"0'"``,
    ``"1"`` ... ``str(k_max)``, and ``"above"``, the total probability of a
    lead above 2 (P[i > 2] of Eq. (7))."""
    _check(alpha)
    if alpha == 0.0:
        return {"0": 1.0, "0'": 0.0, **{str(k): 0.0 for k in range(1, k_max + 1)}, "above": 0.0}
    a = alpha
    den = 2 * a**3 - 4 * a**2 + 1
    p1 = (a - 2 * a**2) / den
    out = {"0": (a - 2 * a**2) / (a * den), "0'": (1 - a) * (a - 2 * a**2) / (1 - 4 * a**2 + 2 * a**3),
           "1": p1}
    r = a / (1 - a)
    for k in range(2, k_max + 1):
        out[str(k)] = r ** (k - 1) * p1
    out["above"] = p1 * r * r / (1 - r) if r < 1 else 0.0
    return out


def sm_revenue_rates(alpha: float, gamma: float) -> tuple[float, float]:
    """(r_pool, r_others) of Eqs. (7) and (6): blocks per mining event that
    end in the main chain."""
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    p = sm_state_probabilities(alpha, 2)
    a, g = alpha, gamma
    others = p["0'"] * g * (1 - a) + p["0'"] * (1 - g) * (1 - a) * 2 + p["0"] * (1 - a)
    pool = p["0'"] * a * 2 + p["0'"] * g * (1 - a) + p["2"] * (1 - a) * 2 + p["above"] * (1 - a)
    return pool, others


def sm_relative_revenue(alpha: float, gamma: float) -> float:
    """The pool's share of the main chain, Eq. (8)."""
    _check(alpha)
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    a, g = alpha, gamma
    return (a * (1 - a) ** 2 * (4 * a + g * (1 - 2 * a)) - a**3) / (1 - a * (1 + (2 - a) * a))


def sm_threshold(gamma: float) -> float:
    """Smallest pool share for which selfish mining pays, Eq. (9)."""
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    return (1 - gamma) / (3 - 2 * gamma)
