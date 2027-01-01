"""B5 temporal evaluation: expanding windows with train-only transformations (extends D27).

D27 (:mod:`usde.arena`) ranks contestants on *one* blocked split: the first ``split``
fraction of the distinct times (rounded up) is the fitting block. :func:`windows` keeps that
rule as its default (``n_windows=1``) and adds expanding windows: window w trains on every
time up to its cut and tests on the next block of the same length as D27's held-out block;
the last window is always D27's split. Cuts are on distinct timestamps, so rows that
share a timestamp always fall on the same side.

Every transformation - imputation of missing values, scaling, lag construction and
parameter selection - is fitted on the training block only, inside
:func:`evaluate`. A regression test changes future values and checks that earlier
predictions do not change.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Arr = NDArray[np.float64]


@dataclass(frozen=True)
class Window:
    train_end: int     # index into distinct times: train on times[:train_end]
    test_end: int      # test on times[train_end:test_end]


def windows(times: Arr, split: float = 0.75, n_windows: int = 1, min_test: int = 3) -> list[Window]:
    t = np.asarray(times)
    if np.any(np.diff(t) < 0):
        raise ValueError("times must be sorted (unordered data cannot be split by time)")
    u = np.unique(t)
    if not 0.3 <= split <= 0.95:
        raise ValueError("split must be in [0.3, 0.95]")
    first = math.ceil(split * len(u))
    if n_windows < 1:
        raise ValueError("n_windows must be >= 1")
    block = len(u) - first
    if block < min_test:
        raise ValueError("held-out block too short")
    # expanding windows step back by one held-out block at a time, so the test blocks are
    # contiguous and disjoint and the last window is exactly the D27 split
    cuts = [first - block * (n_windows - 1 - w) for w in range(n_windows)]
    if cuts[0] < 3:
        raise ValueError("too many windows for the series length")
    return [Window(c, c + block) for c in cuts]


# ---------------------------------------------------------------- train-only transformations
@dataclass(frozen=True)
class Prep:
    fill: float
    mean: float
    scale: float

    @classmethod
    def fit(cls, y: Arr) -> Prep:
        obs = y[np.isfinite(y)]
        if obs.size < 2:
            raise ValueError("training block has fewer than two observed values")
        fill = float(np.median(obs))
        filled = np.where(np.isfinite(y), y, fill)
        sd = float(filled.std())
        return cls(fill, float(filled.mean()), sd if sd > 0 else 1.0)

    def apply(self, y: Arr) -> Arr:
        return (np.where(np.isfinite(y), y, self.fill) - self.mean) / self.scale

    def invert(self, z: Arr) -> Arr:
        return z * self.scale + self.mean


Forecaster = Callable[[Arr, int], Arr]   # (standardised training history, horizon) -> forecasts


def persistence(hist: Arr, h: int) -> Arr:
    return np.full(h, hist[-1])


def ar_forecaster(max_order: int = 3) -> Forecaster:
    """AR(p) by least squares, p chosen by AIC on the training block only."""
    def f(hist: Arr, h: int) -> Arr:
        best: tuple[float, Arr, int] | None = None
        for p in range(1, max_order + 1):
            if len(hist) <= 2 * p + 2:
                break
            X = np.column_stack([hist[p - k - 1:len(hist) - k - 1] for k in range(p)] + [np.ones(len(hist) - p)])
            y = hist[p:]
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            rss = float(np.sum((X @ coef - y) ** 2))
            aic = len(y) * math.log(max(rss / len(y), 1e-300)) + 2 * (p + 1)
            if best is None or aic < best[0]:
                best = (aic, coef, p)
        if best is None:
            return persistence(hist, h)
        _, coef, p = best
        buf = list(hist[-p:])
        out = []
        for _ in range(h):
            nxt = float(np.dot(coef[:p], buf[::-1][:p]) + coef[p])
            out.append(nxt)
            buf.append(nxt)
        return np.array(out)
    return f


def evaluate(times: Arr, y: Arr, forecasters: dict[str, Forecaster], *, split: float = 0.75,
             n_windows: int = 1) -> dict[str, list[dict[str, float]]]:
    """Per-window RMSE of each forecaster on the original scale; missing targets are skipped
    in scoring (never imputed into the score)."""
    t = np.asarray(times, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if t.shape != y.shape:
        raise ValueError("times and values must have the same length")
    u, _inv = np.unique(t, return_inverse=True)
    if len(u) != len(t):
        raise ValueError("evaluate() needs one value per time; aggregate grouped rows first")
    out: dict[str, list[dict[str, float]]] = {k: [] for k in forecasters}
    for w in windows(t, split, n_windows):
        train, test = y[: w.train_end], y[w.train_end: w.test_end]
        prep = Prep.fit(train)
        z = prep.apply(train)
        for name, f in forecasters.items():
            pred = prep.invert(f(z, len(test)))
            ok = np.isfinite(test)
            rmse = float(np.sqrt(np.mean((pred[ok] - test[ok]) ** 2))) if ok.any() else float("nan")
            out[name].append({"train_end_time": float(u[w.train_end - 1]), "test_end_time": float(u[w.test_end - 1]),
                              "n_test": int(ok.sum()), "n_missing": int((~ok).sum()), "rmse": rmse})
    return out


def regime_series(n: int, rng: np.random.Generator, change_at: int | None = None) -> tuple[Arr, Arr]:
    """AR(1) around a level that shifts at ``change_at`` (a regime change)."""
    t = np.arange(n, dtype=np.float64)
    x = np.empty(n)
    x[0] = 0.0
    for i in range(1, n):
        x[i] = 0.8 * x[i - 1] + rng.normal()
    level = np.where(t >= (change_at if change_at is not None else n), 5.0, 0.0)
    return t, x + level
