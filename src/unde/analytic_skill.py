"""Results for Henrich's skill transmission model (PM-334; Am. Antiquity 69
(2004) 197)."""

from __future__ import annotations

import math

from scipy.special import digamma

__all__ = ["skill_change_rate", "critical_learners", "skill_change_rate_logistic"]

EULER = 0.5772156649015329


def skill_change_rate(alpha: float, beta: float, learners: float, share: float = 1.0) -> float:
    """Eq. 2 (share = 1) and Eq. 4: mean change in skill per generation,
    p [-alpha + beta (eps + ln N)]."""
    return share * (-alpha + beta * (EULER + math.log(learners)))


def critical_learners(alpha: float, beta: float) -> float:
    """Eq. 3: the pool of learners above which skill accumulates, N* = exp(alpha/beta - eps)."""
    return math.exp(alpha / beta - EULER)


def skill_change_rate_logistic(alpha: float, beta: float, learners: float) -> float:
    """Appendix C with logistic errors of mean 0: -alpha + beta (psi(N) + eps); setting it to
    zero with beta = 1 gives Eq. A9, alpha = psi(N) + eps."""
    return -alpha + beta * (float(digamma(learners)) + EULER)
