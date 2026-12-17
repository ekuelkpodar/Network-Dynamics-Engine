"""Time derivatives of sampled signals, with the smoothing parameter chosen from the data.

Sparse identification of ``dx/dt = f(x)`` regresses an *estimated* derivative on a
library of terms, so the derivative estimate decides what can be found. This module
offers four methods and records, for every estimate, which parameter was chosen, how,
and what the noise level of the signal appears to be:

* ``fd``: second-order central differences, :func:`numpy.gradient` with
  ``edge_order=2`` on the actual sample times (works on irregular grids; exact for
  polynomials of degree two or less).
* ``savgol``: Savitzky-Golay filter (:func:`scipy.signal.savgol_filter`, polynomial
  order 3, ``deriv=1``). The window is chosen by exact leave-one-out cross-validation
  of the *smoothed signal*: the Savitzky-Golay smoother is a local least-squares
  projection, so the leave-one-out residual at an interior point is
  ``r_i / (1 - h)`` with ``h`` the centre weight of the filter. The window with the
  smallest mean squared leave-one-out residual (over the interior points shared by
  all candidate windows) is used. Needs a uniform grid.
* ``spline``: cubic smoothing spline (:func:`scipy.interpolate.make_smoothing_spline`)
  with the penalty chosen by generalised cross-validation (GCV), differentiated
  analytically. Works on irregular grids.
* ``tv``: total-variation-regularised derivative (``trend_filtered`` with order 0 from
  the MIT-licensed ``derivative`` package, installed with PySINDy). The regularisation
  weight is chosen by the discrepancy principle: the largest weight on a grid whose
  reconstructed signal stays within the estimated noise level of the data (RMS
  residual at most 1.1 times the noise estimate). Needs a uniform grid and the
  optional ``derivative`` package; at most :data:`TV_MAX_POINTS` points.

Uniform grid rule: the grid is uniform when every spacing differs from the median
spacing by at most ``1e-6`` times the median spacing. Methods that need a uniform grid
refuse irregular samples unless ``resample=True``, in which case the signal is
interpolated with a monotone cubic (PCHIP) interpolant onto a uniform grid with the same number of points
and the same end points, differentiated there, and the derivative is interpolated back
to the original times (with a warning in the result).

Noise estimate (all methods): for each run of five consecutive samples, the unit vector
``c`` orthogonal to all cubic polynomials on those five sample times is formed (on a
uniform grid ``c = (1, -4, 6, -4, 1) / sqrt(70)``); ``c . x`` then has standard
deviation ``sigma`` for independent noise of standard deviation ``sigma`` and almost no
contribution from a smooth signal. ``sigma_hat = 1.4826 * median |c . x|`` (the
median absolute value, scaled to a standard deviation for Gaussian noise).
"""

from __future__ import annotations

import warnings as _warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

METHODS: tuple[str, ...] = ("fd", "savgol", "spline", "tv")
#: relative tolerance of the uniform-grid test
UNIFORM_RTOL = 1e-6
#: Savitzky-Golay polynomial order
SAVGOL_ORDER = 3
#: largest Savitzky-Golay window, as a share of the number of points
SAVGOL_MAX_SHARE = 0.2
#: the ``tv`` method builds dense n-by-n matrices; longer signals are refused
TV_MAX_POINTS = 2000
#: discrepancy-principle factor for ``tv``
TV_DISCREPANCY = 1.1
#: ``fd`` warning: estimated noise in the derivative (sigma / (sqrt(2) * median dt))
#: above this share of the standard deviation of the derivative estimate
FD_NOISE_RATIO = 0.05
#: Gaussian consistency factor of the median absolute value
MAD_SCALE = 1.4826


class DerivativeError(ValueError):
    """The derivative cannot be estimated with this method on these samples."""


@dataclass
class DerivativeEstimate:
    """A derivative estimate and how it was obtained."""

    values: FloatArray
    method: str
    #: the parameters used, including the ones chosen from the data
    parameters: dict[str, Any] = field(default_factory=dict)
    #: estimated standard deviation of the measurement noise of ``x``
    noise_sd: float = 0.0
    #: the smoothed signal, when the method produces one
    smoothed: FloatArray | None = None
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """JSON-safe description (without the values)."""
        return {"method": self.method, "parameters": dict(self.parameters), "noise_sd": float(self.noise_sd),
                "warnings": list(self.warnings)}


# ---------------------------------------------------------------- helpers


def is_uniform(t: FloatArray) -> bool:
    """True if all spacings equal the median spacing within :data:`UNIFORM_RTOL`."""
    d = np.diff(np.asarray(t, dtype=float))
    if d.size == 0:
        return True
    med = float(np.median(d))
    return bool(med > 0 and np.all(np.abs(d - med) <= UNIFORM_RTOL * med))


def noise_estimate(t: FloatArray, x: FloatArray) -> float:
    """Standard deviation of the measurement noise of ``x`` (see the module docstring)."""
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 5:
        return 0.0
    if is_uniform(t):
        c = np.array([1.0, -4.0, 6.0, -4.0, 1.0]) / np.sqrt(70.0)
        vals = np.convolve(x, c[::-1], mode="valid")
    else:
        vals = np.empty(n - 4)
        for i in range(n - 4):
            tt = t[i:i + 5]
            s = (tt - tt.mean()) / (np.ptp(tt) or 1.0)
            v = np.vander(s, 4)  # 5 x 4: cubic polynomials
            q, _ = np.linalg.qr(v, mode="complete")
            c = q[:, 4]  # orthogonal to the column space
            vals[i] = float(c @ x[i:i + 5])
    return float(MAD_SCALE * np.median(np.abs(vals)))


def _check(t: FloatArray, x: FloatArray) -> tuple[FloatArray, FloatArray]:
    t = np.asarray(t, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    if t.shape != x.shape:
        raise DerivativeError("t and x must have the same length")
    if t.size < 5:
        raise DerivativeError("at least five samples are needed")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(x))):
        raise DerivativeError("t and x must be finite (drop missing values first)")
    if np.any(np.diff(t) <= 0):
        raise DerivativeError("times must be strictly increasing")
    return t, x


# ----------------------------------------------------------------- methods


def _fd(t: FloatArray, x: FloatArray) -> tuple[FloatArray, dict[str, Any], FloatArray | None]:
    return np.gradient(x, t, edge_order=2), {"edge_order": 2}, None


def _savgol_windows(n: int) -> list[int]:
    hi = max(SAVGOL_ORDER + 2, int(SAVGOL_MAX_SHARE * n))
    lo = SAVGOL_ORDER + 2 if (SAVGOL_ORDER + 2) % 2 == 1 else SAVGOL_ORDER + 3
    return [w for w in range(lo, hi + 1, 2) if w <= n]


def _savgol(t: FloatArray, x: FloatArray, window: int | None) -> tuple[FloatArray, dict[str, Any], FloatArray]:
    from scipy.signal import savgol_coeffs, savgol_filter

    n = x.size
    dt = float(np.median(np.diff(t)))
    params: dict[str, Any] = {"polyorder": SAVGOL_ORDER}
    if window is None:
        windows = _savgol_windows(n)
        if not windows:
            raise DerivativeError(f"too few samples ({n}) for a Savitzky-Golay filter of order {SAVGOL_ORDER}")
        half = windows[-1] // 2
        inner = slice(half, n - half)
        scores: list[float] = []
        for w in windows:
            sm = savgol_filter(x, w, SAVGOL_ORDER, mode="interp")
            h = float(savgol_coeffs(w, SAVGOL_ORDER)[w // 2])
            loo = (x - sm)[inner] / (1.0 - h)
            scores.append(float(np.mean(loo * loo)))
        best = int(np.argmin(scores))
        window = windows[best]
        params.update(selection="leave-one-out cross-validation of the smoothed signal",
                      windows_tried=[windows[0], windows[-1]], cv_score=scores[best])
    else:
        if window % 2 == 0 or window <= SAVGOL_ORDER or window > n:
            raise DerivativeError(f"window must be odd, larger than {SAVGOL_ORDER} and at most {n}")
        params["selection"] = "given"
    params["window"] = int(window)
    params["window_time"] = float(window * dt)
    d = savgol_filter(x, window, SAVGOL_ORDER, deriv=1, delta=dt, mode="interp")
    sm = savgol_filter(x, window, SAVGOL_ORDER, mode="interp")
    return np.asarray(d, dtype=float), params, np.asarray(sm, dtype=float)


def _spline(t: FloatArray, x: FloatArray, lam: float | None) -> tuple[FloatArray, dict[str, Any], FloatArray]:
    from scipy.interpolate import make_smoothing_spline

    # rescale time to [0, 1] so GCV's search is well conditioned; lam is reported in these units
    t0, span = float(t[0]), float(t[-1] - t[0])
    s = (t - t0) / span
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        spl = make_smoothing_spline(s, x, lam=lam)
    d = spl.derivative()(s) / span
    params: dict[str, Any] = {"selection": "generalised cross-validation" if lam is None else "given",
                              "time_scaled_to_unit_interval": True}
    if lam is not None:
        params["lam"] = float(lam)
    return np.asarray(d, dtype=float), params, np.asarray(spl(s), dtype=float)


def tv_available() -> tuple[bool, str]:
    """Whether the ``tv`` method can run (it needs the optional ``derivative`` package)."""
    try:
        import derivative  # type: ignore[import-untyped]  # noqa: F401
    except ImportError:
        return False, "the 'derivative' package is not installed (pip install 'unde[dynamics]')"
    return True, ""


def _tv(t: FloatArray, x: FloatArray, alpha: float | None, noise: float
        ) -> tuple[FloatArray, dict[str, Any], FloatArray]:
    ok, why = tv_available()
    if not ok:
        raise DerivativeError(f"method 'tv' is unavailable: {why}")
    if x.size > TV_MAX_POINTS:
        raise DerivativeError(f"method 'tv' handles at most {TV_MAX_POINTS} points, got {x.size}")
    from derivative import TrendFiltered

    def fit(a: float) -> tuple[FloatArray, FloatArray]:
        tf = TrendFiltered(order=0, alpha=a, max_iter=5000)
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            d = tf.d(x, t, axis=0)
            xs = tf.x(x, t, axis=0)
        return np.asarray(d, dtype=float), np.asarray(xs, dtype=float)

    params: dict[str, Any] = {"order": 0}
    if alpha is None:
        # alpha weights an L1 penalty against a sum of squares over n points: scale with n and x
        scale = float(np.std(x)) or 1.0
        grid = scale * float(np.median(np.diff(t))) * np.geomspace(1e-4, 1e1, 16)
        chosen = float(grid[0])
        d_best, x_best = fit(chosen)
        for a in grid[1:]:
            d_a, x_a = fit(float(a))
            rms = float(np.sqrt(np.mean((x_a - x) ** 2)))
            if rms <= TV_DISCREPANCY * noise:
                chosen, d_best, x_best = float(a), d_a, x_a
            else:
                break
        params.update(alpha=chosen, selection="discrepancy principle (RMS residual <= "
                      f"{TV_DISCREPANCY} x noise estimate)")
        return d_best, params, x_best
    d, xs = fit(float(alpha))
    params.update(alpha=float(alpha), selection="given")
    return d, params, xs


# ----------------------------------------------------------------- public


def estimate_derivative(t: FloatArray, x: FloatArray, method: str = "savgol", *, resample: bool = False,
                        window: int | None = None, lam: float | None = None,
                        alpha: float | None = None) -> DerivativeEstimate:
    """Estimate ``dx/dt`` at the sample times ``t``.

    ``method`` is one of :data:`METHODS`. ``window`` (savgol), ``lam`` (spline) and
    ``alpha`` (tv) fix the smoothing parameter instead of choosing it from the data.
    ``resample`` lets uniform-grid methods run on irregular samples (see the module
    docstring). Raises :class:`DerivativeError` when the method cannot be used.
    """
    if method not in METHODS:
        raise DerivativeError(f"unknown derivative method {method!r}; choose one of {list(METHODS)}")
    t, x = _check(t, x)
    warnings: list[str] = []
    noise = noise_estimate(t, x)
    uniform = is_uniform(t)
    needs_uniform = method in ("savgol", "tv")
    tt, xx = t, x
    if needs_uniform and not uniform:
        if not resample:
            raise DerivativeError(f"method {method!r} needs uniformly spaced samples; these are irregular "
                                  "(use 'fd' or 'spline', or set resample=True)")
        from scipy.interpolate import PchipInterpolator

        tt = np.linspace(t[0], t[-1], t.size)
        xx = np.asarray(PchipInterpolator(t, x)(tt), dtype=float)
        warnings.append(f"irregular samples were resampled to {t.size} uniformly spaced points by monotone "
                        "cubic (PCHIP) interpolation; the derivative was interpolated back to the original times")
    if method == "fd":
        d, params, sm = _fd(tt, xx)
    elif method == "savgol":
        d, params, sm = _savgol(tt, xx, window)
    elif method == "spline":
        d, params, sm = _spline(tt, xx, lam)
    else:
        d, params, sm = _tv(tt, xx, alpha, noise)
    if tt is not t:
        from scipy.interpolate import PchipInterpolator

        d = np.asarray(PchipInterpolator(tt, d)(t), dtype=float)
        sm = None if sm is None else np.asarray(PchipInterpolator(tt, sm)(t), dtype=float)
        params["resampled"] = True
    params["uniform_grid"] = uniform
    if method == "fd":
        dt = float(np.median(np.diff(t)))
        sd_d = float(np.std(d))
        amplified = noise / (np.sqrt(2.0) * dt)
        if sd_d > 0 and amplified > FD_NOISE_RATIO * sd_d:
            warnings.append(f"finite differences on noisy data: the estimated noise in the derivative "
                            f"({amplified:.3g}) is {amplified / sd_d:.1%} of the derivative's standard deviation "
                            f"(warning above {FD_NOISE_RATIO:.0%}); use 'savgol', 'spline' or 'tv'")
    if not np.all(np.isfinite(d)):
        raise DerivativeError(f"method {method!r} produced non-finite values")
    return DerivativeEstimate(values=d, method=method, parameters=params, noise_sd=noise, smoothed=sm,
                              warnings=warnings)


__all__ = [
    "FD_NOISE_RATIO",
    "METHODS",
    "TV_MAX_POINTS",
    "DerivativeError",
    "DerivativeEstimate",
    "estimate_derivative",
    "is_uniform",
    "noise_estimate",
    "tv_available",
]
