"""C4 observation models: frequency recovery under noise and causal filtering.

The simulated signal and the measurement model are kept apart: :func:`signal` is the truth,
:func:`measure` adds Gaussian noise and missing samples (reported, never silently filled).

* :func:`dominant_frequency` - periodogram peak with parabolic refinement (uniform sampling,
  missing samples linearly interpolated *and counted*).
* :func:`causal_lowpass` - a Butterworth filter applied with ``scipy.signal.lfilter``, which
  only uses past and present samples, so its output at time t never depends on later data.
* :func:`heldout_error` - compares filtered and raw measurements against the truth on a
  held-out block of times.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import signal as sps

Arr = NDArray[np.float64]


def signal(t: Arr, freq: float, amp: float = 1.0, phase: float = 0.0) -> Arr:
    return amp * np.sin(2 * np.pi * freq * t + phase)


def measure(x: Arr, noise: float, rng: np.random.Generator, missing: float = 0.0) -> tuple[Arr, dict[str, float]]:
    if noise < 0 or not 0 <= missing < 1:
        raise ValueError("need noise >= 0 and 0 <= missing < 1")
    y = x + rng.normal(0, noise, len(x))
    drop = rng.random(len(x)) < missing
    y[drop] = np.nan
    return y, {"noise_sd": noise, "missing_fraction": float(drop.mean()), "n_missing": int(drop.sum())}


def _fill(y: Arr) -> tuple[Arr, int]:
    ok = np.isfinite(y)
    if ok.sum() < 2:
        raise ValueError("fewer than two observed samples")
    idx = np.arange(len(y))
    return np.interp(idx, idx[ok], y[ok]), int((~ok).sum())


def dominant_frequency(y: Arr, fs: float) -> dict[str, float]:
    yy, n_filled = _fill(y)
    yy = yy - yy.mean()
    f, p = sps.periodogram(yy, fs=fs, window="hann")
    k = int(np.argmax(p[1:]) + 1)
    if 1 <= k < len(p) - 1:
        a, b, c = np.log(p[k - 1:k + 2] + 1e-300)
        shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    else:
        shift = 0.0
    return {"frequency": float(f[k] + shift * (f[1] - f[0])), "resolution": float(f[1] - f[0]),
            "n_interpolated": n_filled}


def causal_lowpass(y: Arr, cutoff: float, fs: float, order: int = 4) -> Arr:
    if not 0 < cutoff < fs / 2:
        raise ValueError("cutoff must be between 0 and the Nyquist frequency")
    yy, _ = _fill(y)
    b, a = sps.butter(order, cutoff, fs=fs)
    zi = sps.lfilter_zi(b, a) * yy[0]
    out, _ = sps.lfilter(b, a, yy, zi=zi)
    return np.asarray(out, dtype=np.float64)


def heldout_error(truth: Arr, raw: Arr, filtered: Arr, start: int) -> dict[str, float]:
    ok = np.isfinite(raw[start:])
    def rm(e: Arr) -> float:
        return float(np.sqrt(np.mean(e ** 2)))

    return {"rmse_raw": rm((raw[start:] - truth[start:])[ok]),
            "rmse_filtered": rm((filtered[start:] - truth[start:])[ok]), "n_heldout": int(ok.sum())}
