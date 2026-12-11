"""Early-warning indicators of an approaching transition in a time series.

A system close to a tipping point recovers slowly from small disturbances
("critical slowing down"), which shows up as rising variance and rising
lag-1 autocorrelation in its fluctuations (Scheffer et al., "Early-warning
signals for critical transitions", Nature 461 (2009) 53-59).  The procedure
here is the metric-based one of Dakos et al., "Methods for detecting early
warnings of critical transitions in time series illustrated using simulated
ecological data", PLoS ONE 7 (2012) e41010:

1. remove the slow trend with a Gaussian kernel smoother;
2. compute variance, lag-1 autocorrelation and skewness of the residuals in a
   rolling window;
3. measure each indicator's trend with Kendall's rank correlation against
   time;
4. judge the trend against surrogate series from an AR(1) process fitted to
   the residuals, which has the same overall variance and autocorrelation but
   no approach to a transition.

The series must be sampled at equal time steps.  A rising indicator is a
warning, not a forecast: indicators can rise without a transition and
transitions can come without warning (Dakos et al., discussion).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage, signal, stats

FloatArray = NDArray[np.float64]
INDICATORS = ("variance", "autocorrelation", "skewness")


def detrend(x: ArrayLike, bandwidth: float) -> FloatArray:
    """Residuals after subtracting a Gaussian-kernel smooth with standard
    deviation ``bandwidth`` (in samples)."""
    v = np.asarray(x, np.float64)
    return np.asarray(v - ndimage.gaussian_filter1d(v, bandwidth, mode="nearest"), np.float64)


def rolling_indicators(x: ArrayLike, window: int) -> dict[str, FloatArray]:
    """Variance, lag-1 autocorrelation and skewness in every window of
    ``window`` consecutive samples.  Entry ``i`` uses samples ``i`` to
    ``i + window - 1``."""
    v = np.asarray(x, np.float64)
    if window < 4 or window > v.size:
        raise ValueError("window must be between 4 samples and the series length")
    c = v - v.mean()  # centring keeps the running sums well conditioned
    w = window

    def wsum(y: FloatArray, length: int, count: int) -> FloatArray:
        s = np.concatenate([[0.0], np.cumsum(y)])
        return np.asarray(s[length:length + count] - s[:count], np.float64)

    k = v.size - w + 1
    s1, s2, s3 = wsum(c, w, k), wsum(c * c, w, k), wsum(c ** 3, w, k)
    mean = s1 / w
    ss = np.maximum(s2 - s1 * mean, 0.0)
    var = ss / (w - 1)
    m2 = ss / w
    m3 = (s3 - 3 * mean * s2 + 2 * w * mean ** 3) / w
    # lag-1 autocorrelation: Pearson correlation of (x[i..i+w-2], x[i+1..i+w-1])
    m = w - 1
    sa, sb = wsum(c[:-1], m, k), wsum(c[1:], m, k)
    saa, sbb = wsum(c[:-1] ** 2, m, k), wsum(c[1:] ** 2, m, k)
    sab = wsum(c[:-1] * c[1:], m, k)
    with np.errstate(invalid="ignore", divide="ignore"):
        ac = (sab - sa * sb / m) / np.sqrt((saa - sa * sa / m) * (sbb - sb * sb / m))
        skew = m3 / m2 ** 1.5
    return {"variance": var, "autocorrelation": ac, "skewness": skew}


def kendall_tau(y: ArrayLike) -> float:
    """Kendall's rank correlation of a series with time (NaNs ignored)."""
    v = np.asarray(y, np.float64)
    ok = np.isfinite(v)
    if ok.sum() < 3:
        return math.nan
    return float(stats.kendalltau(np.flatnonzero(ok), v[ok]).statistic)


@dataclass
class EarlyWarning:
    """Rolling indicators, their trends and (optionally) significance."""

    window: int
    bandwidth: float | None
    index: NDArray[np.int64]
    """Index of the last sample of each window: the indicator at ``index[i]``
    uses only data up to that sample."""
    indicators: dict[str, FloatArray]
    tau: dict[str, float]
    p_value: dict[str, float] = field(default_factory=dict)
    """One-sided: the fraction of surrogate series whose trend is at least as
    strongly rising as the data's."""
    n_surrogates: int = 0
    ar1: tuple[float, float] | None = None
    """(coefficient, innovation standard deviation) of the AR(1) null model."""

    def to_dict(self) -> dict[str, Any]:
        return {"window": self.window, "bandwidth": self.bandwidth, "tau": self.tau,
                "p_value": self.p_value, "n_surrogates": self.n_surrogates, "ar1": self.ar1}


def early_warning(
    x: ArrayLike,
    *,
    window: float = 0.5,
    bandwidth: float | None = 0.1,
    n_surrogates: int = 0,
    seed: int = 0,
) -> EarlyWarning:
    """Compute early-warning indicators for an evenly sampled series.

    ``window`` and ``bandwidth`` are fractions of the series length when
    below 1, otherwise numbers of samples.  Half the series for the window is
    the default of Dakos et al.; the bandwidth of a tenth of the series is this
    package's choice and should be varied to check that a result does not
    depend on it.  ``bandwidth=None`` skips detrending (use it only for series
    that are already stationary fluctuations).

    Give the part of the series *before* the transition; including the
    transition itself would produce a trivial rise.
    """
    v = np.asarray(x, np.float64).ravel()
    if not np.all(np.isfinite(v)):
        raise ValueError("the series contains missing or infinite values")
    n = v.size
    if n < 20:
        raise ValueError("at least 20 samples are needed")
    w = round(window * n) if window < 1 else int(window)
    bw = None if bandwidth is None else (bandwidth * n if bandwidth < 1 else float(bandwidth))
    res = v if bw is None else detrend(v, bw)
    ind = rolling_indicators(res, w)
    tau = {k: kendall_tau(ind[k]) for k in INDICATORS}
    out = EarlyWarning(w, bw, np.arange(w - 1, n), ind, tau)
    if n_surrogates > 0:
        r = res - res.mean()
        denom = float((r[:-1] ** 2).sum())
        phi = float((r[:-1] * r[1:]).sum() / denom) if denom > 0 else 0.0
        phi = min(max(phi, -0.999), 0.999)
        sd = float(np.std(r[1:] - phi * r[:-1]))
        rng = np.random.default_rng(seed)
        count = dict.fromkeys(INDICATORS, 0)
        valid = dict.fromkeys(INDICATORS, 0)
        for _ in range(n_surrogates):
            e = rng.normal(0.0, sd, n)
            e[0] /= math.sqrt(1 - phi * phi)  # start in the stationary distribution
            s = signal.lfilter([1.0], [1.0, -phi], e)
            si = rolling_indicators(s, w)
            for k in INDICATORS:
                ts = kendall_tau(si[k])
                if math.isfinite(ts) and math.isfinite(tau[k]):
                    valid[k] += 1
                    count[k] += ts >= tau[k]
        out.p_value = {k: (count[k] / valid[k] if valid[k] else math.nan) for k in INDICATORS}
        out.n_surrogates = n_surrogates
        out.ar1 = (phi, sd)
    return out
