"""Closed forms for the q-model of force propagation (PM-320).  The functions
are re-exported by :mod:`unde.analytic`.

Each function names the equation of the model's source (Coppersmith, Liu,
Majumdar, Narayan, Witten, Phys. Rev. E 53, 4673 (1996), read as
arXiv:cond-mat/9511105) and the condition under which it holds.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import special

Floats = NDArray[np.float64]

__all__ = ["qmodel_load_density", "qmodel_load_variance", "qmodel_share_above", "qmodel_unloaded_share"]


def _shape(sites_below: int, exponent: float) -> float:
    if sites_below < 2 or not exponent > 0:
        raise ValueError("need at least two sites below and an exponent above 0")
    return float(sites_below * exponent)


def qmodel_load_density(v: Any, sites_below: int, exponent: float = 1.0) -> Floats:
    """Probability density of the load on a site divided by the mean load of
    its layer, deep in the pile: a gamma density with shape N r and mean 1,
    (N r)^(N r) v^(N r - 1) exp(-N r v) / Γ(N r).  N is the number of sites
    below a site and r the exponent of the fraction density, proportional to
    the product of q^(r - 1); r = 1 is the uniform case, for which this is
    N^N v^(N - 1) exp(-N v) / (N - 1)! (Eq. 2.24 of the source).  Exact in the
    limit of large depth (Sec. II D 1 and II D 2 of the source: the Laplace
    transform (1 + s/(N r))^(-N r))."""
    k = _shape(sites_below, exponent)
    x = np.asarray(v, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.exp(k * np.log(k) + (k - 1.0) * np.log(x) - k * x - special.gammaln(k))
    return np.asarray(np.where(x > 0, out, 0.0), np.float64)


def qmodel_load_variance(sites_below: int, exponent: float = 1.0) -> float:
    """Variance of load / mean load deep in the pile, 1/(N r): the variance of
    the gamma law of :func:`qmodel_load_density`.  Same conditions."""
    return 1.0 / _shape(sites_below, exponent)


def qmodel_share_above(level: float, sites_below: int, exponent: float = 1.0) -> float:
    """Share of sites whose load exceeds ``level`` times the mean load of
    their layer, deep in the pile: the upper tail of the gamma law of
    :func:`qmodel_load_density`.  Same conditions."""
    k = _shape(sites_below, exponent)
    return float(special.gammaincc(k, k * max(float(level), 0.0)))


def qmodel_unloaded_share(sites_below: int) -> float:
    """Share of sites below the top layer that carry only their own weight
    when every site passes its whole load to one site below, chosen at random
    (the critical case, fractions 0 and 1): ((N - 1)/N)^N, the probability
    that none of the N sites resting on a site chooses it.  Exact at every
    depth from the second layer on; follows from the definition of the model
    (Sec. II B of the source)."""
    if sites_below < 2:
        raise ValueError("need at least two sites below")
    return float(((sites_below - 1) / sites_below) ** sites_below)
