"""B4 uncertainty tools: resampling, exact intervals and coverage checks.

* :func:`bootstrap_ci` - percentile bootstrap over *independent runs* (the unit resampled is
  a whole run, never a time step inside one).
* :func:`block_bootstrap_ci` - moving-block bootstrap for one dependent series; ``block`` is
  chosen before looking at results.
* :func:`clopper_pearson` - the exact binomial interval.
* :func:`coverage_check` - repeats an interval procedure on independent synthetic trials with
  a predefined number of trials and seed, and reports the observed coverage with its
  binomial standard error, so a nominal 95 % claim is tested rather than assumed.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy import stats

Arr = NDArray[np.float64]
Interval = tuple[float, float]


def bootstrap_ci(runs: Arr, stat: Callable[[Arr], float] = np.mean, *, level: float = 0.95, n_boot: int = 2000,
                 rng: np.random.Generator) -> Interval:
    x = np.asarray(runs, dtype=np.float64)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("need at least two independent runs")
    if np.any(~np.isfinite(x)):
        raise ValueError("runs contain missing or non-finite values")
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = np.array([stat(x[i]) for i in idx])
    a = (1 - level) / 2
    return float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))


def block_bootstrap_ci(series: Arr, block: int, stat: Callable[[Arr], float] = np.mean, *, level: float = 0.95,
                       n_boot: int = 2000, rng: np.random.Generator) -> Interval:
    x = np.asarray(series, dtype=np.float64)
    n = len(x)
    if not 1 <= block <= n // 2:
        raise ValueError("block must be between 1 and half the series length")
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    offs = np.arange(block)
    boots = np.array([stat(x[(s[:, None] + offs).ravel()[:n]]) for s in starts])
    a = (1 - level) / 2
    return float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))


def clopper_pearson(k: int, n: int, level: float = 0.95) -> Interval:
    if not 0 <= k <= n or n < 1:
        raise ValueError("need 0 <= k <= n and n >= 1")
    a = 1 - level
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def coverage_check(make_trial: Callable[[np.random.Generator], tuple[Interval, float]], n_trials: int,
                   seed: int) -> dict[str, float]:
    """``make_trial(rng)`` returns (interval, true value). Trials use independent spawned streams."""
    ss = np.random.SeedSequence([seed, 129])
    hits = 0
    for child in ss.spawn(n_trials):
        (lo, hi), truth = make_trial(np.random.Generator(np.random.PCG64(child)))
        hits += lo <= truth <= hi
    cov = hits / n_trials
    return {"coverage": cov, "se": float(np.sqrt(cov * (1 - cov) / n_trials)), "n_trials": n_trials}


def ar1(n: int, phi: float, rng: np.random.Generator, mu: float = 0.0) -> Arr:
    """A stationary AR(1) series with unit innovation variance (dependent data for tests)."""
    x = np.empty(n)
    x[0] = rng.normal(0, 1 / np.sqrt(1 - phi ** 2))
    e = rng.normal(0, 1, n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x + mu


def birthday_exact(n: int, days: int = 365) -> float:
    """P(at least two of n share a birthday) - an exact distribution for Monte Carlo checks."""
    p = 1.0
    for k in range(n):
        p *= (days - k) / days
    return 1 - p
