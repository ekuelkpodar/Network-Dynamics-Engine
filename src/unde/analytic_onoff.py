"""Aggregate of idealized ON/OFF sources with heavy-tailed periods
(W. Willinger, M. S. Taqqu, R. Sherman and D. V. Wilson, 'Self-similarity
through high-variability: statistical analysis of Ethernet LAN traffic at
the source level', SIGCOMM '95, the conference version of the IEEE/ACM
Trans. Networking article of 1997; results for PM-457).

Sec. II: each source's reward sequence W(l) is 1 in an ON-period and 0 in
an OFF-period.  Periods are i.i.d., each ON with probability 1/2, with
lengths U satisfying P(U > u) ~ c u^(-alpha), 1 < alpha < 2 (Eq. 1).  The
first renewal S_0 has P(S_0 = u) = P(U >= u + 1) / E(U), which makes the
sequence stationary.  M i.i.d. sources are summed and aggregated over
blocks of b slots, W*_(M,b)(j).  Theorem 1: W*_(M,b) behaves as
bM/2 + b^H M^(1/2) G_(H,sigma)(j), with H = (3 - alpha)/2 and (as printed)
sigma^2 = c / (4 E(U) 2 (alpha - 1)(2 - alpha)(3 - alpha)).

The period law used here is the discrete Pareto P(U >= u) = u^(-alpha),
u = 1, 2, ..., so P(U > u) = (u + 1)^(-alpha) (c = 1) and E(U) = zeta(alpha).
In the idealized model two slots k apart are in the same period exactly
when no renewal falls between them, so the covariance of one source's
reward is r(k) = P(S_0 >= k) / 4, which gives the block variance exactly.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.special import zeta

__all__ = [
    "onoff_block_variance",
    "onoff_covariance",
    "onoff_hurst",
    "onoff_mean_period",
    "onoff_sigma2_limit",
    "onoff_sigma2_printed",
    "onoff_tail",
    "onoff_variance_time_slope",
]

Floats = NDArray[np.float64]


def onoff_tail(u: float | Floats, alpha: float) -> float | Floats:
    """P(U > u) = (u + 1)^(-alpha) for the discrete Pareto period law (u >= 0)."""
    return np.power(np.asarray(u, dtype=float) + 1.0, -alpha)


def onoff_mean_period(alpha: float) -> float:
    """E(U) = sum_(u >= 1) u^(-alpha) = zeta(alpha) (finite for alpha > 1)."""
    if alpha <= 1:
        raise ValueError("the mean period is finite only for alpha > 1")
    return float(zeta(alpha))


def onoff_covariance(k: int | NDArray[np.int64], alpha: float) -> float | Floats:
    """Covariance of one idealized source's reward at lag k: r(k) = P(S_0 >= k) / 4,
    with P(S_0 >= k) = sum_(u >= k) P(U > u) / E(U) = zeta(alpha, k + 1) / zeta(alpha)."""
    kk = np.asarray(k, dtype=float)
    out = 0.25 * zeta(alpha, kk + 1.0) / zeta(alpha)
    return float(out) if np.ndim(out) == 0 else np.asarray(out, dtype=float)


def onoff_block_variance(b: int, alpha: float, sources: int = 1) -> float:
    """Exact variance of W*_(M,b)(j) for M idealized sources:
    M (b/4 + 2 sum_(k=1..b-1) (b - k) r(k))."""
    k = np.arange(1, b)
    r = np.asarray(onoff_covariance(k, alpha)) if b > 1 else np.zeros(0)
    return float(sources * (b / 4.0 + 2.0 * np.sum((b - k) * r)))


def onoff_hurst(alpha: float) -> float:
    """H = (3 - alpha)/2 for 1 < alpha < 2 (Theorem 1); 1/2 when the periods
    have finite variance (alpha >= 2), when the limit is white noise (Sec. II)."""
    return (3.0 - alpha) / 2.0 if alpha < 2 else 0.5


def onoff_sigma2_printed(alpha: float, c: float = 1.0) -> float:
    """sigma^2 of Theorem 1 as the copy prints it: c / (4 E(U) 2 (alpha-1)(2-alpha)(3-alpha))."""
    return c / (4.0 * onoff_mean_period(alpha) * 2.0 * (alpha - 1.0) * (2.0 - alpha) * (3.0 - alpha))


def onoff_sigma2_limit(alpha: float, c: float = 1.0) -> float:
    """lim Var(W*_(1,b)) / b^(2H) from the model's own covariance r(k) ~ c k^(1-alpha) / (4 E(U)(alpha-1)):
    2 c / (4 E(U)(alpha-1)(2-alpha)(3-alpha)), four times the printed sigma^2."""
    return 2.0 * c / (4.0 * onoff_mean_period(alpha) * (alpha - 1.0) * (2.0 - alpha) * (3.0 - alpha))


def onoff_variance_time_slope(x: Floats, levels: int = 6) -> float:
    """Slope of log Var(X^(m)) against log m for m = 1, 2, 4, ..., 2^(levels-1), where X^(m)
    is the series averaged over non-overlapping blocks of m.  It is 2H - 2 for a
    self-similar series (variance-time plot)."""
    x = np.asarray(x, dtype=float)
    ms, vs = [], []
    for i in range(levels):
        m = 2**i
        n = len(x) // m
        if n < 8:
            break
        vs.append(float(x[: n * m].reshape(n, m).mean(axis=1).var()))
        ms.append(m)
    if len(ms) < 2:
        return float("nan")
    return float(np.polyfit(np.log(ms), np.log(vs), 1)[0])
