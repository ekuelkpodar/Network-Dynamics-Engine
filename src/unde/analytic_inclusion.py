"""Exact stationary marginals of the inclusion process on a finite lattice
(Grosskinsky, Redig and Vafayi, J. Stat. Phys. 142 (2011), Sections 2.2 and
4.2; PM-566)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaln

__all__ = ["canonical_marginal", "inclusion_weights"]


def inclusion_weights(m: float, kmax: int) -> NDArray[np.float64]:
    """log w(n) = log Gamma(m/2 + n) - log n! - log Gamma(m/2), the weights of (4)."""
    n = np.arange(kmax + 1)
    return gammaln(m / 2 + n) - gammaln(n + 1) - gammaln(m / 2)


def canonical_marginal(m: float, n_sites: int, k: int,
                       lam: NDArray[np.float64] | None = None) -> NDArray[np.float64]:
    """Exact marginals of the canonical measure mu^K (Section 2.2: the product measure (4)
    conditioned on K particles) for every site; ``lam`` are the lambda_i (all ones for the
    SIP).  Returns an (N, K + 1) array of probabilities."""
    lw = inclusion_weights(m, k)
    lam = np.ones(n_sites) if lam is None else np.asarray(lam, float)
    n = np.arange(k + 1)
    site = [lw + n * np.log(x) for x in lam]  # log of w(n) lambda_i^n

    def conv(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
        out = np.full(k + 1, -np.inf)
        for s in range(k + 1):
            out[s] = np.logaddexp.reduce(a[: s + 1] + b[s::-1])
        return out

    # prefix and suffix convolutions of all sites but one
    pre = [np.where(n == 0, 0.0, -np.inf)]
    for i in range(n_sites):
        pre.append(conv(pre[-1], site[i]))
    suf = [np.where(n == 0, 0.0, -np.inf)]
    for i in range(n_sites - 1, -1, -1):
        suf.append(conv(suf[-1], site[i]))
    suf = suf[::-1]
    out = np.empty((n_sites, k + 1))
    for i in range(n_sites):
        rest = conv(pre[i], suf[i + 1])
        lp = site[i] + rest[::-1]
        out[i] = np.exp(lp - np.logaddexp.reduce(lp))
    return out
