"""Exact results for the cultural market model (PM-270).  The functions are
re-exported by :mod:`unde.analytic`.

Each function states the assumption under which its result holds.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]

__all__ = [
    "market_download_moments_independent", "market_download_moments_polya",
    "market_sampling_probabilities", "market_social_weight",
]


def _appeal(appeal: Any) -> Floats:
    a = np.asarray(appeal, np.float64)
    if a.ndim != 1 or np.any(a < 0) or not a.sum() > 0:
        raise ValueError("appeal must be a list of non-negative numbers, not all zero")
    return np.asarray(a / a.sum(), np.float64)


def market_sampling_probabilities(appeal: Any, downloads: Any, signal: float,
                                  availability: Any = None) -> Floats:
    """Probability that the next listen picks each song when download counts
    are visible: V_i (D_i + α A_i) divided by its sum over songs (Krumme,
    Cebrian, Pickard, Pentland 2012, "Model Description").  ``availability``
    gives V for every song at its present position (default: all equal);
    ``appeal`` is scaled to sum to 1.  The definition of the model."""
    a = _appeal(appeal)
    d = np.asarray(downloads, np.float64)
    v = np.ones_like(a) if availability is None else np.asarray(availability, np.float64)
    if d.shape != a.shape or v.shape != a.shape or np.any(d < 0) or np.any(v < 0) or not signal > 0:
        raise ValueError("need one non-negative download count and availability per song, and signal > 0")
    w = v * (d + signal * a)
    return np.asarray(w / w.sum(), np.float64)


def market_social_weight(total_downloads: float, signal: float) -> float:
    """Share of the sampling weight that comes from the download counts rather
    than from appeal, when every position is equally available: with n
    downloads in all, n / (n + α).  Exact; follows from the sampling
    probability because the appeals sum to 1."""
    if total_downloads < 0 or not signal > 0:
        raise ValueError("need total_downloads >= 0 and signal > 0")
    return float(total_downloads / (total_downloads + signal))


def market_download_moments_polya(listens: int, appeal: Any, signal: float) -> tuple[Floats, Floats]:
    """Mean and variance of every song's download count after ``listens``
    listens when every listen ends in a download (quality 1) and every position
    is equally available.  The market is then a Pólya urn that starts with
    α A_i balls of colour i and gains one ball of the drawn colour per draw, so
    the counts follow the Dirichlet-multinomial distribution: mean n A_i and
    variance n A_i (1 - A_i)(n + α)/(1 + α).  Exact under those two conditions."""
    a = _appeal(appeal)
    n = int(listens)
    if n < 0 or not signal > 0:
        raise ValueError("need listens >= 0 and signal > 0")
    return (np.asarray(n * a, np.float64),
            np.asarray(n * a * (1.0 - a) * (n + signal) / (1.0 + signal), np.float64))


def market_download_moments_independent(listens: int, appeal: Any, quality: Any) -> tuple[Floats, Floats]:
    """Mean and variance of every song's download count after ``listens``
    listens when download counts are not visible and every position is equally
    available.  Each listen then picks song i with probability A_i and
    downloads it with probability q_i, independently of all other listens, so
    D_i is binomial: mean n A_i q_i, variance n A_i q_i (1 - A_i q_i).  Exact."""
    a = _appeal(appeal)
    q = np.broadcast_to(np.asarray(quality, np.float64), a.shape)
    n = int(listens)
    if n < 0 or np.any(q < 0) or np.any(q > 1):
        raise ValueError("need listens >= 0 and quality between 0 and 1")
    p = a * q
    return np.asarray(n * p, np.float64), np.asarray(n * p * (1.0 - p), np.float64)
