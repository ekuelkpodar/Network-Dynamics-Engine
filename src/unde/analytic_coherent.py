"""Results for the coherent-noise model (PM-379, Newman, Sneppen,
'Avalanches, scaling and coherent noise', Phys. Rev. E 54, 6226 (1996)),
for exponentially distributed stresses with M = 1.

* :func:`coherent_threshold_density`: the time-averaged threshold density.
  The source's balance, Eq. (5), gives W / (f + e^(-x/sigma)).  Here the
  balance is taken in the order the two steps are done (renewal by f, then
  the stress), which gives (S + f (1 - e)) / (f + e - f e) with e =
  e^(-x/sigma) and S the mean share renewed by the stress; it is exact for
  the time average at any N and differs from Eq. (5) by order f;
* :func:`coherent_source_threshold_density`: Eq. (5) with W from Eq. (6);
* :func:`coherent_mean_avalanche_full_renewal`: with f = 1 every threshold
  is new at the stress, so the mean avalanche is N E[min(eta, 1)] =
  N sigma (1 - e^(-1/sigma));
* :func:`coherent_taa_avalanche_density`: the time-averaged approximation,
  Eqs. (9) and (10), for the avalanche size as a fraction of N.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

__all__ = ["coherent_mean_avalanche_full_renewal", "coherent_source_threshold_density",
           "coherent_taa_avalanche_density", "coherent_threshold_density"]


def coherent_threshold_density(x: NDArray[np.float64] | float, f: float,
                               sigma: float) -> NDArray[np.float64]:
    """Time-averaged density of thresholds on [0, 1), seen after whole steps.

    With e = exp(-x/sigma) and S the mean share renewed by the stress, the
    balance p = ((1 - f) p + f)(1 - e) + S gives p = (S + f (1 - e)) / (f + e - f e);
    S is fixed by normalisation (numerically)."""
    grid = (np.arange(200_000) + 0.5) / 200_000
    e = np.exp(-grid / sigma)
    den = f + e * (1.0 - f)
    share = (1.0 - (f * (1.0 - e) / den).mean()) / (1.0 / den).mean()
    ex = np.exp(-np.asarray(x, np.float64) / sigma)
    return np.asarray((share + f * (1.0 - ex)) / (f + ex * (1.0 - f)))


def coherent_source_threshold_density(x: NDArray[np.float64] | float, f: float,
                                      sigma: float) -> NDArray[np.float64]:
    """Eq. (5) with W of Eq. (6)."""
    w = f / sigma / math.log((f * math.exp(1.0 / sigma) + 1.0) / (f + 1.0))
    return np.asarray(w / (f + np.exp(-np.asarray(x, np.float64) / sigma)))


def coherent_mean_avalanche_full_renewal(n: int, sigma: float) -> float:
    """N sigma (1 - exp(-1/sigma))."""
    return n * sigma * (1.0 - math.exp(-1.0 / sigma))


def coherent_taa_avalanche_density(s: NDArray[np.float64] | float, f: float,
                                   sigma: float) -> NDArray[np.float64]:
    """p_aval(s) of Eq. (9), with eta(s) from the exact form of Eq. (10)."""
    ss = np.asarray(s, np.float64)
    big = math.log((1.0 + f * math.exp(1.0 / sigma)) / (1.0 + f))
    eta = sigma * np.log(((1.0 + f) * np.exp(ss * big) - 1.0) / f)
    w = f / sigma / math.log((f * math.exp(1.0 / sigma) + 1.0) / (f + 1.0))
    return np.asarray(np.exp(-eta / sigma) * (f + np.exp(-eta / sigma)) / (w * sigma))
