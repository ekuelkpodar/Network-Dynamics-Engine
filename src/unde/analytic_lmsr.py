"""Logarithmic market scoring rules (R. Hanson, 'Logarithmic market scoring
rules for modular combinatorial information aggregation', J. Prediction
Markets 1 (2007); results for PM-347).

Scoring rules (p. 6): logarithmic s_i = a_i + b log r_i, quadratic
s_i = a_i + b r_i - b sum_j r_j^2 / 2.  A market scoring rule pays each
report r_t the amount s_i(r_t) - s_i(r_(t-1)), so the patron's total is
s_i(r_T) - s_i(r_0) (p. 7).  The logarithmic rule is the exponential market
maker of Eq. (6), with inference rule Eq. (7); its largest expected cost is
b times the entropy of r_0 (Costs).  Theorem 1: a bet on A given B under
the logarithmic rule preserves p(B) and p(C | A B) and the like; Theorem 2:
other rules move p(B).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

__all__ = ["msr_conditional_bet", "msr_entropy", "msr_inference", "msr_market_maker", "msr_score"]

Floats = NDArray[np.float64]
Rule = Literal["log", "quadratic"]


def msr_score(r: Floats, b: float, rule: Rule = "log") -> Floats:
    """s_i(r) for every event i, with a_i = 0."""
    if rule == "log":
        out: Floats = b * np.log(r)
    else:
        out = b * r - b * float(r @ r) / 2.0
    return out


def msr_market_maker(x: Floats, b: float, a: Floats | None = None) -> Floats:
    """Eq. (6): m_i(x) = exp((-a_i - x_i)/b) / sum_j exp((-a_j - x_j)/b)."""
    z = -(np.zeros_like(x) if a is None else a) - x
    z = (z - z.max()) / b
    e = np.exp(z)
    out: Floats = e / e.sum()
    return out


def msr_inference(p: Floats, b: float, rule: Rule = "log") -> Floats:
    """The matrix grad_i m_j at prices p: Eq. (7) for the logarithmic rule,
    -(1_ij - 1/I)/b for the quadratic rule's market maker (p_i = 1/I +
    (mean x - x_i)/b, from p = m(-s(p)))."""
    n = len(p)
    if rule == "log":
        out: Floats = -(np.diag(p) - np.outer(p, p)) / b
    else:
        out = -(np.eye(n) - 1.0 / n) / b
    return out


def msr_conditional_bet(p: Floats, in_a: NDArray[np.bool_], in_b: NDArray[np.bool_], b: float,
                        amount: float, rule: Rule = "log", steps: int = 2000) -> Floats:
    """Prices after a bet on A given B: the trader gains 'pays 1 if A and B'
    against 'pays 1 if B and not A' at the fair rate (Eq. 3), nothing on
    not-B (the market maker's inventory moves by y = -gain), integrated in ``steps`` small trades (dp_i = sum_j y_j grad_j m_i)
    with total gain ``amount`` on A and B."""
    p = p.astype(np.float64).copy()
    for _ in range(steps):
        ab, nab = float(p[in_a & in_b].sum()), float(p[~in_a & in_b].sum())
        y = np.zeros_like(p)
        y[in_a & in_b] = -amount / steps  # y is the market maker's side of the trade
        y[~in_a & in_b] = amount / steps * ab / nab  # fair: sum y_i p_i = 0
        p = p + y @ msr_inference(p, b, rule)
        p = np.clip(p, 1e-300, None)
        p = p / p.sum()
    return p


def msr_entropy(p: Floats) -> float:
    """-sum p_i log p_i (the logarithmic rule's largest expected cost is b
    times this, for initial report p)."""
    q = p[p > 0]
    return float(-(q * np.log(q)).sum())
