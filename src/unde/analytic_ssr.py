"""Exact results for the noisy sample-space-reducing process (PM-565;
Corominas-Murtra, Hanel and Thurner, PNAS 112 (2015) 5348-5353)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "ssr_frequency_exponent",
    "ssr_mean_steps_per_restart",
    "ssr_power_law",
    "ssr_transition_matrix",
    "ssr_visit_distribution",
]


def ssr_visit_distribution(n: int, lam: float) -> NDArray[np.float64]:
    """Stationary visiting distribution p(i), i = 1..N, of Eq. 5.  Subtracting Eq. 5 at i and
    i + 1 gives p(i) = p(i + 1) (1 + lambda / i), so p(i) is proportional to the product of
    (1 + lambda/k) over k = i..N-1, which behaves as i^-lambda (Eq. 6)."""
    k = np.arange(1, n, dtype=np.float64)
    logs = np.log1p(lam / k)
    tail = np.concatenate([np.cumsum(logs[::-1])[::-1], [0.0]])
    p: NDArray[np.float64] = np.exp(tail - tail.max())
    return p / p.sum()


def ssr_power_law(n: int, lam: float) -> NDArray[np.float64]:
    """Eq. 6's asymptotic form i^-lambda, normalised on 1..N (Eq. 1 at lambda = 1)."""
    i = np.arange(1, n + 1, dtype=np.float64)
    p = i ** -lam
    return p / p.sum()


def ssr_transition_matrix(n: int, lam: float) -> NDArray[np.float64]:
    """P[i-1, j-1] = P(i | j) of Eq. 4 (columns sum to one)."""
    P = np.full((n, n), (1.0 - lam) / n)
    for j in range(2, n + 1):
        P[: j - 1, j - 1] += lam / (j - 1)
    P[:, 0] = 1.0 / n
    return P


def ssr_frequency_exponent(lam: float) -> float:
    """Exponent alpha = (1 + lambda) / lambda of the frequency distribution."""
    return (1.0 + lam) / lam


def ssr_mean_steps_per_restart(n: int, lam: float) -> float:
    """Mean number of steps between visits to state 1: 1 / p(1)."""
    return float(1.0 / ssr_visit_distribution(n, lam)[0])
