"""Named epidemic patterns of one observed series (shared by D24 summaries and the D27 pattern scores).

For a series ``y`` (counts or fractions) at increasing times ``t``:

* ``peak_time`` — the first time of the maximum;
* ``peak_value`` — the maximum;
* ``final_size`` — the last value of a cumulative or removed series when one is given
  (``final_size_kind = "cumulative"``), else the area under ``y`` by the trapezoid rule
  (``final_size_kind = "area"``): with prevalence the area is the person-time infectious,
  which is the final size times the mean infectious period;
* ``growth_rate`` — the slope of ``log y`` against ``t`` by least squares on the rise:
  from the first positive value to the first time ``y`` reaches a quarter of the peak;
* ``time_to_half_peak`` — the first time ``y`` reaches half its peak;
* ``series`` — ``y`` interpolated at ``N_SERIES_POINTS`` equally spaced times from ``t[0]`` to ``t[-1]``.

A pattern that is not defined is NaN and :attr:`Patterns.reasons` says why (no cases,
no rise, fewer than ``MIN_RISE_POINTS`` points on the rise, a non-positive value on the
rise). Nothing is fitted beyond the log-linear slope; no seed is used.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

PATTERNS: tuple[str, ...] = ("peak_time", "peak_value", "final_size", "growth_rate", "time_to_half_peak")
#: patterns that are counts (log1p-transformed in the summary vector)
COUNT_PATTERNS = ("peak_value", "final_size")
N_SERIES_POINTS = 10
MIN_RISE_POINTS = 3
RISE_FRACTION = 0.25


@dataclass
class Patterns:
    """The patterns of one series, with the reasons for any NaN."""

    values: dict[str, float]
    series_t: FloatArray
    series: FloatArray
    final_size_kind: str
    reasons: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        def num(v: float) -> float | None:
            return float(v) if np.isfinite(v) else None

        return {"values": {k: num(v) for k, v in self.values.items()}, "final_size_kind": self.final_size_kind,
                "series_t": [float(x) for x in self.series_t], "series": [num(x) for x in self.series],
                "reasons": dict(self.reasons)}


def _check(t: Sequence[float] | FloatArray, y: Sequence[float] | FloatArray) -> tuple[FloatArray, FloatArray]:
    ta = np.asarray(t, np.float64)
    ya = np.asarray(y, np.float64)
    if ta.ndim != 1 or ta.shape != ya.shape:
        raise ValueError("times and values must be 1-D of the same length")
    if ta.size < 2:
        raise ValueError("patterns need at least two observations")
    if not (np.all(np.isfinite(ta)) and np.all(np.isfinite(ya))):
        raise ValueError("times and values must be finite")
    if np.any(np.diff(ta) <= 0):
        raise ValueError("times must be increasing")
    return ta, ya


def growth_rate(t: FloatArray, y: FloatArray) -> tuple[float, str | None]:
    """Log-linear slope on the rise to ``RISE_FRACTION`` of the peak, or NaN with the reason."""
    peak = float(y.max())
    if peak <= 0:
        return float("nan"), "no cases"
    pos = np.flatnonzero(y > 0)
    start = int(pos[0])
    end = int(np.flatnonzero(y >= RISE_FRACTION * peak)[0])
    if end <= start:
        return float("nan"), "no rise: the series starts at or above a quarter of its peak"
    seg_t, seg_y = t[start:end + 1], y[start:end + 1]
    if seg_t.size < MIN_RISE_POINTS:
        return float("nan"), f"fewer than {MIN_RISE_POINTS} points on the rise"
    if np.any(seg_y <= 0):
        return float("nan"), "a zero value on the rise (log undefined)"
    slope = float(np.polyfit(seg_t, np.log(seg_y), 1)[0])
    return slope, None


def patterns(t: Sequence[float] | FloatArray, y: Sequence[float] | FloatArray, *,
             cumulative: Sequence[float] | FloatArray | None = None) -> Patterns:
    """The patterns of ``y`` at times ``t``; ``cumulative`` (same times) gives the final size if known."""
    ta, ya = _check(t, y)
    reasons: dict[str, str] = {}
    peak = float(ya.max())
    i_peak = int(np.argmax(ya))
    vals: dict[str, float] = {"peak_time": float(ta[i_peak]), "peak_value": peak}
    if cumulative is not None:
        _, ca = _check(ta, cumulative)
        vals["final_size"] = float(ca[-1])
        kind = "cumulative"
    else:
        vals["final_size"] = float(np.sum(0.5 * (ya[1:] + ya[:-1]) * np.diff(ta)))
        kind = "area"
    vals["growth_rate"], why = growth_rate(ta, ya)
    if why:
        reasons["growth_rate"] = why
    if peak > 0:
        vals["time_to_half_peak"] = float(ta[int(np.flatnonzero(ya >= 0.5 * peak)[0])])
    else:
        vals["time_to_half_peak"] = float("nan")
        reasons["time_to_half_peak"] = "no cases"
        reasons["peak_time"] = "no cases: the peak time is the first time"
    st = np.linspace(ta[0], ta[-1], N_SERIES_POINTS)
    return Patterns(values=vals, series_t=st, series=np.interp(st, ta, ya), final_size_kind=kind, reasons=reasons)


def summary_names(prefix: str = "") -> list[str]:
    """Names of the entries of :func:`summary_vector`."""
    p = f"{prefix}:" if prefix else ""
    return [f"{p}{k}" for k in PATTERNS] + [f"{p}series[{i}]" for i in range(N_SERIES_POINTS)]


def summary_vector(t: Sequence[float] | FloatArray, y: Sequence[float] | FloatArray, *,
                   cumulative: Sequence[float] | FloatArray | None = None) -> FloatArray:
    """The patterns as a finite vector for distances and neural estimators.

    Counts (peak value, final size, the 10 series values) enter as ``log(1 + max(x, 0))``. An
    undefined growth rate enters as 0 (no growth) and an undefined time to half-peak as
    the first time; both rules are stated in D-24.
    """
    pt = patterns(t, y, cumulative=cumulative)
    v = dict(pt.values)
    if not np.isfinite(v["growth_rate"]):
        v["growth_rate"] = 0.0
    if not np.isfinite(v["time_to_half_peak"]):
        v["time_to_half_peak"] = float(np.asarray(t, np.float64)[0])
    out = [np.log1p(max(v[k], 0.0)) if k in COUNT_PATTERNS else v[k] for k in PATTERNS]
    out += list(np.log1p(np.clip(pt.series, 0.0, None)))
    return np.asarray(out, np.float64)


__all__ = ["COUNT_PATTERNS", "N_SERIES_POINTS", "PATTERNS", "Patterns", "growth_rate", "patterns", "summary_names",
           "summary_vector"]
