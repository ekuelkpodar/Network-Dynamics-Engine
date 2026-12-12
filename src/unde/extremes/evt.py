"""Extreme-value statistics: how large is the 1-in-m event?

Two standard models, both fitted by maximum likelihood, following Coles,
"An Introduction to Statistical Modeling of Extreme Values" (Springer, 2001):

* peaks over threshold: exceedances of a high threshold ``u`` follow a
  generalised Pareto distribution (Coles ch. 4); the m-observation return
  level is his Eq. 4.12;
* block maxima: the largest value in each block follows a generalised extreme
  value distribution (ch. 3); the return level is his Eq. 3.4.

Shape convention: ``xi > 0`` is a heavy (power-law) tail with tail exponent
``1/xi``, ``xi = 0`` an exponential tail, ``xi < 0`` a bounded one.  (SciPy's
``genextreme`` uses the opposite sign.)

Intervals are either normal intervals from the observed information matrix
(the delta method, Coles Sections 3.3.3 and 4.3.3) or parametric-bootstrap
percentile intervals.  Delta intervals are symmetric and too narrow on the
upper side when extrapolating far beyond the data; prefer the bootstrap there.
Both assume independent observations, which realisations of an ensemble are.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import optimize, stats

FloatArray = NDArray[np.float64]


def _box(xi: float, log_y: float) -> float:
    """(exp(xi * log_y) - 1) / xi, continuous at xi = 0."""
    a = xi * log_y
    if abs(a) < 1e-8:
        return log_y * (1.0 + a / 2.0)
    return math.expm1(a) / xi


def _hessian(f: Callable[[FloatArray], float], p: FloatArray) -> FloatArray:
    k = p.size
    h = 1e-4 * np.maximum(np.abs(p), 1e-2)
    out = np.empty((k, k))
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k)
            ej = np.zeros(k)
            ei[i] = h[i]
            ej[j] = h[j]
            v = (f(p + ei + ej) - f(p + ei - ej) - f(p - ei + ej) + f(p - ei - ej)) / (4 * h[i] * h[j])
            out[i, j] = out[j, i] = v
    return out


def _cov(f: Callable[[FloatArray], float], p: FloatArray) -> FloatArray:
    try:
        cov = np.linalg.inv(_hessian(f, p))
    except np.linalg.LinAlgError:
        return np.full((p.size, p.size), np.nan)
    if not np.all(np.isfinite(cov)) or np.any(np.diag(cov) <= 0):
        return np.full((p.size, p.size), np.nan)
    return np.asarray(cov, np.float64)


def _grad(f: Callable[[FloatArray], float], p: FloatArray) -> FloatArray:
    h = 1e-5 * np.maximum(np.abs(p), 1e-2)
    g = np.empty(p.size)
    for i in range(p.size):
        e = np.zeros(p.size)
        e[i] = h[i]
        g[i] = (f(p + e) - f(p - e)) / (2 * h[i])
    return g


def _normal_interval(est: float, var: float, level: float) -> tuple[float, float]:
    if not np.isfinite(var) or var < 0:
        return (math.nan, math.nan)
    z = float(stats.norm.ppf(0.5 + level / 2))
    half = z * math.sqrt(var)
    return (est - half, est + half)


# ------------------------------------------------------------------ GPD
def _gpd_nll(p: FloatArray, y: FloatArray) -> float:
    xi, sigma = float(p[0]), float(p[1])
    if sigma <= 0:
        return math.inf
    if abs(xi) < 1e-9:
        return float(y.size * math.log(sigma) + y.sum() / sigma)
    z = 1.0 + xi * y / sigma
    if np.any(z <= 0):
        return math.inf
    return float(y.size * math.log(sigma) + (1.0 + 1.0 / xi) * np.log(z).sum())


def _gpd_mle(y: FloatArray, start: tuple[float, float] | None = None) -> FloatArray:
    if start is not None:  # a good starting point is known (bootstrap refits)
        res = optimize.minimize(_gpd_nll, np.array(start), args=(y,), method="Nelder-Mead",
                                options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 1000})
        return np.asarray(res.x, np.float64)
    m, v = float(y.mean()), float(y.var())
    xi0 = 0.5 * (1.0 - m * m / v) if v > 0 else 0.0
    xi0 = min(max(xi0, -0.4), 0.9)
    best: Any = None
    for start in ((xi0, m * (1 - xi0)), (0.1, m), (-0.1, m)):
        res = optimize.minimize(_gpd_nll, np.array(start), args=(y,), method="Nelder-Mead",
                                options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 2000})
        if best is None or res.fun < best.fun:
            best = res
    return np.asarray(best.x, np.float64)


@dataclass(frozen=True)
class GPDFit:
    """Generalised Pareto fit to the exceedances of ``threshold``."""

    threshold: float
    xi: float
    sigma: float
    n_exceed: int
    n: int
    cov: FloatArray
    """Covariance of (xi, sigma)."""
    loglik: float

    @property
    def rate(self) -> float:
        """Fraction of observations above the threshold."""
        return self.n_exceed / self.n

    @property
    def xi_se(self) -> float:
        return float(math.sqrt(self.cov[0, 0])) if np.isfinite(self.cov[0, 0]) else math.nan

    def _level(self, m: float, xi: float, sigma: float, rate: float) -> float:
        return self.threshold + sigma * _box(xi, math.log(m * rate))

    def return_level(
        self, m: float, *, level: float = 0.95,
        method: Literal["delta", "bootstrap"] = "delta", n_boot: int = 500, seed: int = 0,
    ) -> tuple[float, float, float]:
        """The value exceeded on average once in ``m`` observations, with an
        interval: (estimate, low, high).  Needs ``m * rate > 1``, i.e. a level
        above the threshold."""
        if m * self.rate <= 1:
            raise ValueError(f"1-in-{m:g} is below the threshold; use the empirical quantile "
                             f"(the threshold is exceeded once in {1 / self.rate:.3g})")
        est = self._level(m, self.xi, self.sigma, self.rate)
        if method == "delta":
            p = np.array([self.xi, self.sigma, self.rate])
            g = _grad(lambda q: self._level(m, float(q[0]), float(q[1]), float(q[2])), p)
            cov = np.zeros((3, 3))
            cov[:2, :2] = self.cov
            cov[2, 2] = self.rate * (1 - self.rate) / self.n
            lo, hi = _normal_interval(est, float(g @ cov @ g), level)
            return est, lo, hi
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(n_boot):
            k = int(rng.binomial(self.n, self.rate))
            if k < 5:
                continue
            y = stats.genpareto.rvs(self.xi, scale=self.sigma, size=k, random_state=rng)
            xi, sigma = _gpd_mle(np.asarray(y, np.float64), (self.xi, self.sigma))
            if m * k / self.n > 1:
                vals.append(self._level(m, float(xi), float(sigma), k / self.n))
        q = np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2]) if vals else [math.nan] * 2
        return est, float(q[0]), float(q[1])

    def exceedance_probability(self, x: float) -> float:
        """Fitted P(X > x) for ``x`` at or above the threshold."""
        if x < self.threshold:
            raise ValueError("x is below the threshold; use the empirical frequency")
        return self.rate * float(stats.genpareto.sf(x - self.threshold, self.xi, scale=self.sigma))

    def to_dict(self) -> dict[str, Any]:
        return {"threshold": self.threshold, "xi": self.xi, "sigma": self.sigma,
                "xi_se": self.xi_se, "n_exceed": self.n_exceed, "n": self.n, "rate": self.rate,
                "loglik": self.loglik}


def fit_gpd(x: ArrayLike, threshold: float | None = None, *, quantile: float = 0.9) -> GPDFit:
    """Fit a generalised Pareto distribution to the values above ``threshold``.

    When no threshold is given the ``quantile`` of the sample is used (0.9 by
    default: this package's choice, a common starting point, not a rule; check
    it with :func:`mean_excess`, which should be roughly linear above a valid
    threshold).  Needs at least 20 exceedances.
    """
    v = np.asarray(x, np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        raise ValueError("no data")
    u = float(np.quantile(v, quantile)) if threshold is None else float(threshold)
    y = v[v > u] - u
    if y.size < 20:
        raise ValueError(f"only {y.size} values exceed the threshold {u:g}; at least 20 are "
                         "needed for a generalised Pareto fit")
    p = _gpd_mle(y)
    return GPDFit(u, float(p[0]), float(p[1]), int(y.size), int(v.size),
                  _cov(lambda q: _gpd_nll(q, y), p), -_gpd_nll(p, y))


def mean_excess(x: ArrayLike, n_points: int = 50) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Mean excess plot: thresholds, mean of (x - u | x > u), and its standard
    error.  Linear in ``u`` where a generalised Pareto tail holds (slope
    ``xi / (1 - xi)``)."""
    v = np.sort(np.asarray(x, np.float64).ravel())
    us = np.unique(np.quantile(v, np.linspace(0.0, 0.98, n_points)))
    me, se, keep = [], [], []
    for u in us:
        y = v[v > u] - u
        if y.size >= 5:
            keep.append(u)
            me.append(y.mean())
            se.append(y.std(ddof=1) / math.sqrt(y.size))
    return np.asarray(keep), np.asarray(me), np.asarray(se)


# ------------------------------------------------------------------ GEV
def _gev_nll(p: FloatArray, z: FloatArray) -> float:
    mu, sigma, xi = float(p[0]), float(p[1]), float(p[2])
    if sigma <= 0:
        return math.inf
    s = (z - mu) / sigma
    if abs(xi) < 1e-9:
        return float(z.size * math.log(sigma) + s.sum() + np.exp(-s).sum())
    w = 1.0 + xi * s
    if np.any(w <= 0):
        return math.inf
    return float(z.size * math.log(sigma) + (1.0 + 1.0 / xi) * np.log(w).sum()
                 + (w ** (-1.0 / xi)).sum())


@dataclass(frozen=True)
class GEVFit:
    """Generalised extreme value fit to block maxima."""

    mu: float
    sigma: float
    xi: float
    n_blocks: int
    cov: FloatArray
    """Covariance of (mu, sigma, xi)."""
    loglik: float

    @staticmethod
    def _level(period: float, mu: float, sigma: float, xi: float) -> float:
        y = -math.log1p(-1.0 / period)
        return mu + sigma * _box(-xi, math.log(y)) * -1.0

    def return_level(self, period: float, *, level: float = 0.95) -> tuple[float, float, float]:
        """The value exceeded by a block maximum on average once in ``period``
        blocks, with a delta-method interval: (estimate, low, high)."""
        if period <= 1:
            raise ValueError("period must exceed 1 block")
        p = np.array([self.mu, self.sigma, self.xi])
        est = self._level(period, *p)
        g = _grad(lambda q: self._level(period, float(q[0]), float(q[1]), float(q[2])), p)
        lo, hi = _normal_interval(est, float(g @ self.cov @ g), level)
        return est, lo, hi

    def to_dict(self) -> dict[str, Any]:
        return {"mu": self.mu, "sigma": self.sigma, "xi": self.xi, "n_blocks": self.n_blocks,
                "loglik": self.loglik}


def fit_gev(maxima: ArrayLike) -> GEVFit:
    """Fit a generalised extreme value distribution to block maxima (at least
    20 blocks)."""
    z = np.asarray(maxima, np.float64).ravel()
    z = z[np.isfinite(z)]
    if z.size < 20:
        raise ValueError(f"only {z.size} block maxima; at least 20 are needed")
    sd = float(z.std())
    if sd == 0:
        raise ValueError("all block maxima are equal")
    s0 = sd * math.sqrt(6) / math.pi
    m0 = float(z.mean()) - 0.5772156649 * s0
    best: Any = None
    for xi0 in (0.1, -0.1, 0.4):
        res = optimize.minimize(_gev_nll, np.array([m0, s0, xi0]), args=(z,), method="Nelder-Mead",
                                options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 6000})
        if best is None or res.fun < best.fun:
            best = res
    p = np.asarray(best.x, np.float64)
    return GEVFit(float(p[0]), float(p[1]), float(p[2]), int(z.size),
                  _cov(lambda q: _gev_nll(q, z), p), -float(best.fun))


def block_maxima(x: ArrayLike, block: int) -> FloatArray:
    """Maxima of consecutive blocks of ``block`` observations (a trailing
    partial block is dropped)."""
    v = np.asarray(x, np.float64).ravel()
    k = v.size // block
    if k == 0:
        raise ValueError("fewer observations than one block")
    return np.asarray(v[: k * block].reshape(k, block).max(axis=1), np.float64)
