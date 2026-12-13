"""Exact results for the production-network shock model (PM-140).  The
functions are re-exported by :mod:`unde.analytic`.

Source: Acemoglu, Carvalho, Ozdaglar and Tahbaz-Salehi, 'The Network Origins
of Aggregate Fluctuations' (working paper of October 2011, Universitat Pompeu
Fabra Economics Working Paper 1291; the working paper of Econometrica 80,
1977 (2012)).  Each function names the equation it implements.  ``shares`` is
always the matrix W of the source: entry (i, j) is the share of good j in the
intermediate inputs of sector i, and every row sums to one (Assumption 1).
All work on dense arrays and are meant for small cases.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]

__all__ = [
    "production_aggregate_volatility", "production_degrees", "production_influence_vector",
    "production_second_order_interconnectivity", "production_star_influence",
    "production_volatility_lower_bound",
]


def _shares(shares: Any) -> Floats:
    w = np.asarray(shares, np.float64)
    if w.ndim != 2 or w.shape[0] != w.shape[1] or w.shape[0] < 1:
        raise ValueError("the input shares form a square matrix")
    if w.min() < 0.0 or not np.allclose(w.sum(axis=1), 1.0, atol=1e-10):
        raise ValueError("input shares are not negative and every row sums to one (Assumption 1)")
    return w


def production_influence_vector(shares: Any, labour_share: float) -> Floats:
    """The influence vector v' = (alpha / n) 1' [I - (1 - alpha) W]^-1
    (Acemoglu et al., Eq. 4): the weight of every sector's log productivity
    shock in the logarithm of real value added, y = v' eps (Eq. 3), and the
    sector's share of total sales (Eq. 5).  Sums to one.  Needs
    0 < alpha < 1.  Exact."""
    w = _shares(shares)
    if not 0.0 < labour_share < 1.0:
        raise ValueError("the labour share lies strictly between 0 and 1")
    n = w.shape[0]
    out: Floats = np.linalg.solve(np.eye(n) - (1.0 - labour_share) * w.T, np.full(n, labour_share / n))
    return out


def production_aggregate_volatility(shares: Any, labour_share: float, shock_sd: float) -> float:
    """The standard deviation of aggregate output for independent sector
    shocks of standard deviation sigma each: sigma ||v||_2 (Acemoglu et al.,
    Sec. 3.1, the expression above Eq. 6).  Exact."""
    v = production_influence_vector(shares, labour_share)
    return float(shock_sd * np.sqrt(v @ v))


def production_degrees(shares: Any) -> tuple[Floats, Floats]:
    """The degrees d_i = sum_j w_ji (Acemoglu et al., Sec. 2: the weighted
    out-degree of sector i as a supplier) and the second-order degrees
    q_i = sum_j d_j w_ji (Eq. 11).  Both average to one."""
    w = _shares(shares)
    d: Floats = w.sum(axis=0)
    q: Floats = w.T @ d
    return d, q


def production_second_order_interconnectivity(shares: Any) -> float:
    """tau_2(W) = sum_i sum_{j != i} sum_{k != i, j} w_ji w_ki d_j d_k
    (Acemoglu et al., Definition 3, Eq. 9), by the triple sum as written."""
    w = _shares(shares)
    n = w.shape[0]
    d = w.sum(axis=0)
    total = 0.0
    for i in range(n):
        for j in range(n):
            if j == i or w[j, i] == 0.0:
                continue
            for k in range(n):
                if k != i and k != j:
                    total += w[j, i] * w[k, i] * d[j] * d[k]
    return float(total)


def production_star_influence(n: int, labour_share: float) -> Floats:
    """The influence vector of the star economy in which sector 1 is the only
    supplier of every sector, itself included (Acemoglu et al., Example 1
    continued, Sec. 3.1): v = (alpha / n) 1 + (1 - alpha) e_1.  Its Euclidean
    norm stays above 1 - alpha however many sectors there are.  Exact."""
    if n < 1:
        raise ValueError("an economy has at least one sector")
    out: Floats = np.full(n, labour_share / n)
    out[0] += 1.0 - labour_share
    return out


def production_volatility_lower_bound(shares: Any, labour_share: float) -> float:
    """A lower bound on ||v||_2 from the first two terms of the series for v
    (Acemoglu et al., proof of Theorem 2, Eq. 16):
    ||v||_2^2 >= alpha^2 (3 - 2 alpha) / n + alpha^2 (1 - alpha)^2 sum_i d_i^2 / n^2.
    Holds for every economy that satisfies Assumption 1."""
    w = _shares(shares)
    n = w.shape[0]
    d = w.sum(axis=0)
    a = labour_share
    return float(np.sqrt(a * a * (3.0 - 2.0 * a) / n + a * a * (1.0 - a) ** 2 * float(d @ d) / n**2))
