"""Normal, gamma and Poisson variates on the explicit-state generator of
:mod:`unde.engines.rng`, usable inside Numba kernels.

* normal: Box and Muller's transformation.
* gamma: Marsaglia and Tsang's squeeze method for a shape of at least 1; for a
  shape k below 1, a gamma variate of shape k + 1 times U^(1/k).  For a very
  small shape the result underflows to exactly 0, which is the correct limit:
  a gamma variate of shape 0 is 0.
* Poisson: multiplication of uniforms for a mean below 10, Hörmann's
  transformed rejection (PTRS) above.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from numpy.typing import NDArray

from .rng import uniform

_TWO_PI = 2.0 * math.pi


@njit(cache=True)
def normal(s: NDArray[np.uint64]) -> float:
    """Standard normal variate."""
    return math.sqrt(-2.0 * math.log(1.0 - uniform(s))) * math.cos(_TWO_PI * uniform(s))


@njit(cache=True)
def gamma(s: NDArray[np.uint64], shape: float) -> float:
    """Gamma variate with the given shape and scale 1 (0 for a shape of 0)."""
    if shape <= 0.0:
        return 0.0
    boost = 1.0
    if shape < 1.0:
        boost = uniform(s) ** (1.0 / shape)
        shape += 1.0
    d = shape - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    while True:
        x = normal(s)
        v = 1.0 + c * x
        if v <= 0.0:
            continue
        v = v * v * v
        u = 1.0 - uniform(s)
        if u < 1.0 - 0.0331 * x * x * x * x or math.log(u) < 0.5 * x * x + d * (1.0 - v + math.log(v)):
            return boost * d * v


@njit(cache=True)
def poisson(s: NDArray[np.uint64], mean: float) -> int:
    """Poisson variate with the given mean."""
    if mean <= 0.0:
        return 0
    if mean < 10.0:
        limit = math.exp(-mean)
        k = 0
        product = uniform(s)
        while product > limit:
            k += 1
            product *= uniform(s)
        return k
    root = math.sqrt(mean)
    log_mean = math.log(mean)
    b = 0.931 + 2.53 * root
    a = -0.059 + 0.02483 * b
    inv_alpha = 1.1239 + 1.1328 / (b - 3.4)
    vr = 0.9277 - 3.6224 / (b - 2.0)
    while True:
        u = uniform(s) - 0.5
        v = 1.0 - uniform(s)
        us = 0.5 - abs(u)
        if us <= 0.0:
            continue
        k = int(math.floor((2.0 * a / us + b) * u + mean + 0.43))  # noqa: RUF046  (keeps k an integer in the compiled kernel)
        if us >= 0.07 and v <= vr:
            return k
        if k < 0 or (us < 0.013 and v > us):
            continue
        if (math.log(v) + math.log(inv_alpha) - math.log(a / (us * us) + b)
                <= -mean + k * log_mean - math.lgamma(k + 1.0)):
            return k
