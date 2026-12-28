"""Mean search times of one-dimensional intermittent search with a static
detection phase (PM-462; Benichou, Loverdo, Moreau and Voituriez, Rev. Mod.
Phys. 83 (2011) 81-129, Appendix A.1.a)."""

from __future__ import annotations

import math

__all__ = ["intermittent_static_1d_mean_time", "intermittent_static_1d_mean_time_large_b",
           "intermittent_static_1d_optimum"]


def intermittent_static_1d_mean_time(tau1: float, tau2: float, a: float, b: float, v: float,
                                     k: float) -> float:
    """Exact mean first-passage time (A13), averaged over a uniform start in phase 1:
    t_m = (tau1 + tau2)/b [b/(k tau1) + (b - a)^3/(3 V^2 tau2^2)
          + beta (b - a)^2/(V tau2) coth(a/(V tau2 beta)) + (b - a) beta^2],
    beta = sqrt(1/(k tau1) + 1).  The coth argument is read as a/(V tau2 beta), the only
    reading that gives (A14) for b >> a."""
    beta = math.sqrt(1.0 / (k * tau1) + 1.0)
    x = a / (v * tau2 * beta)
    return (tau1 + tau2) / b * (b / (k * tau1) + (b - a) ** 3 / (3 * v ** 2 * tau2 ** 2)
                                + beta * (b - a) ** 2 / (v * tau2) / math.tanh(x)
                                + (b - a) * beta ** 2)


def intermittent_static_1d_mean_time_large_b(tau1: float, tau2: float, a: float, b: float,
                                             v: float, k: float) -> float:
    """The b >> a approximation (A14): (tau1 + tau2)(b^2/(3 V^2 tau2^2) + (1/(k tau1) + 1) b/a)."""
    return (tau1 + tau2) * (b ** 2 / (3 * v ** 2 * tau2 ** 2) + (1.0 / (k * tau1) + 1.0) * b / a)


def intermittent_static_1d_optimum(a: float, b: float, v: float, k: float) -> tuple[float, float]:
    """Durations minimising (A14): tau1 = sqrt(a/(V k)) (b/(12 a))^(1/4) (A15) and
    tau2 = (a/V) sqrt(b/(3 a)) (A16)."""
    return (math.sqrt(a / (v * k)) * (b / (12 * a)) ** 0.25, a / v * math.sqrt(b / (3 * a)))
