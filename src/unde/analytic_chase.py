"""Exact and limiting results for the escape model (PM-534) and the
Richardson model it contains (Kordzakhia 2005).  Re-exported by
:mod:`unde.analytic`.
"""

from __future__ import annotations

import math

from scipy.optimize import brentq
from scipy.stats import gamma as _gamma

__all__ = ["escape_growth_profile", "escape_lambda_c", "richardson_level_mean", "richardson_speeds"]


def escape_lambda_c(d: int) -> float:
    """lambda_c = (2d - 1) + sqrt((2d - 1)^2 - 1) on the homogeneous tree of
    degree d + 1 (Theorem 1): type 1 survives with positive probability for
    1 < lambda < lambda_c and dies out for lambda > lambda_c.  Exact (a
    limit statement on the infinite tree)."""
    k = 2 * d - 1
    return k + math.sqrt(k * k - 1)


def _rate(x: float) -> float:
    return x - math.log(x) - 1.0


def escape_growth_profile(c: float, lam: float, d: float) -> float:
    """g(c): lim (1/n) log E M_n(n/c) = -g(c), the growth profile of type 1
    (Sec. 1 and Sec. 4): (lambda/c - log(lambda/c) - 1) - log d for c <= 1,
    plus (1/c - log(1/c) - 1) for 1 < c < lambda, and (1/c - log(1/c) - 1)
    - log d for c >= lambda."""
    if c <= 1.0:
        return _rate(lam / c) - math.log(d)
    if c < lam:
        return _rate(lam / c) + _rate(1.0 / c) - math.log(d)
    return _rate(1.0 / c) - math.log(d)


def richardson_speeds(d: float) -> tuple[float, float]:
    """(a, b), the speeds of occupation and invasion of the Richardson model
    with rate 1 on the tree of degree d + 1: the two roots, a < 1 < b, of
    f(c) = 1/c - log(1/c) - 1 - log d (Proposition 1).  Exact."""
    def f(c: float) -> float:
        return _rate(1.0 / c) - math.log(d)
    return float(brentq(f, 1e-12, 1.0)), float(brentq(f, 1.0, 10.0 * d + 10.0))


def richardson_level_mean(n: int, t: float, d: int, rate: float = 1.0) -> float:
    """E N_n(t), the mean number of vertices at distance n >= 1 from the root
    occupied at time t by the Richardson model started from the root: the
    (d + 1) d^(n - 1) vertices of the level times the probability that a sum
    of n exponentials of the given rate is at most t (Sec. 3, proof of Eq.
    4 and Eq. 7).  Exact on the tree, and on a finite tree of depth at least n."""
    return float((d + 1) * d ** (n - 1) * float(_gamma.cdf(t, a=n, scale=1.0 / rate)))
