"""Results for the urn model with triggering (PM-400; Tria, Loreto, Servedio
and Strogatz, Sci. Rep. 4 (2014) 5890)."""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["label_entropy", "reshuffled", "urn_heaps_exponent", "urn_zipf_exponent"]


def urn_heaps_exponent(rho: float, nu: float) -> float:
    """Heaps' exponent of the simple urn with triggering: D(N) ~ N^beta with beta = nu/rho
    when triggering is weaker than reinforcement (nu < rho, Fig. 1e caption), and linear
    growth (beta = 1) when it is stronger."""
    return min(nu / rho, 1.0)


def urn_zipf_exponent(rho: float, nu: float) -> float:
    """Zipf exponent alpha = 1/beta of the frequency-rank tail (Fig. 1j caption)."""
    return 1.0 / urn_heaps_exponent(rho, nu)


def label_entropy(labels: Any) -> dict[int, float]:
    """Normalized entropy S(k) of the Methods: for each label A occurring k >= 2 times, the
    sub-sequence from A's first occurrence is cut into k equal intervals, f_i counts A in
    interval i, S_A(k) = -sum (f_i/k) log(f_i/k) / log k; S(k) averages S_A over the labels
    occurring k times."""
    lab = np.asarray(labels, dtype=np.int64)
    n = lab.size
    order = np.argsort(lab, kind="stable")
    _, starts, counts = np.unique(lab[order], return_index=True, return_counts=True)
    sums: dict[int, list[float]] = {}
    for start, k in zip(starts, counts, strict=True):
        if k < 2:
            continue
        pos = order[start:start + k]
        first = pos[0]
        length = n - first
        bins = np.minimum(((pos - first) * k) // length, k - 1)
        f = np.bincount(bins, minlength=k).astype(np.float64) / k
        f = f[f > 0]
        sums.setdefault(int(k), []).append(float(-(f * np.log(f)).sum() / np.log(k)))
    return {k: float(np.mean(v)) for k, v in sorted(sums.items())}


def reshuffled(labels: Any, seed: int = 0) -> np.ndarray:
    """The global reshuffle of the Methods: the whole sequence in random order."""
    out = np.array(labels, dtype=np.int64)
    np.random.default_rng(seed).shuffle(out)
    return out
