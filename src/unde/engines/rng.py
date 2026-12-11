"""Explicit-state pseudo-random numbers usable inside Numba kernels.

Kernels never touch Numba's hidden per-thread generator.  Each realisation owns
a four-word xoshiro256++ state (Blackman & Vigna), seeded through splitmix64
from one 64-bit integer, so a realisation's output depends only on its seed and
not on thread count or scheduling.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from numpy.typing import NDArray

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31 = np.uint64(30), np.uint64(27), np.uint64(31)
_S17, _S23, _S41, _S45, _S19, _S11 = (
    np.uint64(17),
    np.uint64(23),
    np.uint64(41),
    np.uint64(45),
    np.uint64(19),
    np.uint64(11),
)
_INV53 = 1.0 / 9007199254740992.0


@njit(cache=True)
def seed_state(seed: np.uint64) -> NDArray[np.uint64]:
    """Expand one 64-bit seed into a xoshiro256++ state with splitmix64."""
    s = np.empty(4, dtype=np.uint64)
    x = np.uint64(seed)
    for i in range(4):
        x = x + _GOLDEN
        z = x
        z = (z ^ (z >> _S30)) * _M1
        z = (z ^ (z >> _S27)) * _M2
        s[i] = z ^ (z >> _S31)
    return s


@njit(cache=True)
def next_u64(s: NDArray[np.uint64]) -> np.uint64:
    """Advance the state and return 64 random bits (xoshiro256++)."""
    a = s[0] + s[3]
    result = ((a << _S23) | (a >> _S41)) + s[0]
    t = s[1] << _S17
    s[2] ^= s[0]
    s[3] ^= s[1]
    s[1] ^= s[2]
    s[0] ^= s[3]
    s[2] ^= t
    s[3] = (s[3] << _S45) | (s[3] >> _S19)
    return result  # type: ignore[no-any-return]


@njit(cache=True)
def uniform(s: NDArray[np.uint64]) -> float:
    """Uniform float in [0, 1) with 53 random bits."""
    return float(next_u64(s) >> _S11) * _INV53


@njit(cache=True)
def exponential(s: NDArray[np.uint64], rate: float) -> float:
    """Exponential variate with the given rate (mean 1/rate)."""
    return -math.log(1.0 - uniform(s)) / rate


@njit(cache=True)
def randint(s: NDArray[np.uint64], n: int) -> int:
    """Uniform integer in [0, n).  Bias is below 2**-53 * n."""
    k = int(uniform(s) * n)
    return k if k < n else n - 1


def derive_seeds(seed: int, n: int) -> NDArray[np.uint64]:
    """Per-realisation seeds for an experiment.

    Realisation ``k`` always receives the same value regardless of ``n``
    (each child is spawned by index), so a single run can reproduce any
    member of an ensemble.
    """
    root = np.random.SeedSequence(seed)
    out = np.empty(n, dtype=np.uint64)
    for k in range(n):
        child = np.random.SeedSequence(entropy=root.entropy, spawn_key=(k,))
        out[k] = child.generate_state(1, dtype=np.uint64)[0]
    return out
