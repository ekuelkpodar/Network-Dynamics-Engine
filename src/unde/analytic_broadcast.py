"""Results of Ni, Tseng, Chen, Sheu, 'The broadcast storm problem in a
mobile ad hoc network', Proc. MobiCom '99, 151-162 (1999), for PM-456
(broadcast-storm rule).  Lengths are in units of the transmission radius r.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

__all__ = ["bs_additional_coverage", "bs_contention_free", "bs_disk_points", "bs_distance_for_coverage",
           "bs_eac", "bs_eac1", "bs_intc"]


def bs_intc(d: float) -> float:
    """INTC(d): the area where two unit disks whose centres are d apart overlap."""
    if d >= 2.0:
        return 0.0
    return float(2 * np.arccos(d / 2) - d / 2 * np.sqrt(4 - d * d))


def bs_additional_coverage(d: float) -> float:
    """(pi r^2 - INTC(d)) / (pi r^2): the share of a rebroadcast at distance d
    that the first broadcast did not cover (Section 2.2.1)."""
    return 1.0 - bs_intc(d) / np.pi


def bs_eac1() -> float:
    """EAC(1): the expected additional coverage of a rebroadcast by a host
    placed uniformly in the sender's range, about 0.41 (Section 2.2.1)."""
    return float(quad(lambda x: 2 * x * bs_additional_coverage(x), 0.0, 1.0)[0])


def bs_distance_for_coverage(a: float) -> float:
    """The distance d at which the additional coverage equals a (the source
    matches EAC(2) = 0.187 with D = 147 m for r = 500 m)."""
    return float(brentq(lambda d: bs_additional_coverage(d) - a, 0.0, 1.0))


def bs_disk_points(k: int, seed: int = 0) -> np.ndarray:
    """k points spread uniformly over the unit disk (a fixed sample)."""
    rng = np.random.default_rng(seed)
    r = np.sqrt(rng.random(k))
    t = 2 * np.pi * rng.random(k)
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def bs_eac(k: int, samples: int = 2000, points: int = 2000, seed: int = 1) -> float:
    """EAC(k): the expected share of a host's range not covered by k hosts
    placed uniformly in that range (Fig. 3), by simulation as in the source."""
    rng = np.random.default_rng(seed)
    pts = bs_disk_points(points, seed + 1)
    total = 0.0
    for _ in range(samples):
        hosts = bs_disk_points(k, int(rng.integers(1 << 31)))
        d2 = ((pts[:, None, :] - hosts[None, :, :]) ** 2).sum(axis=2)
        total += float((d2 > 1.0).all(axis=1).mean())
    return total / samples


def bs_contention_free(n: int, samples: int = 20_000, seed: int = 2) -> np.ndarray:
    """cf(n, k), k = 0..n: the probability that exactly k of n hosts placed
    uniformly in a sender's range have no other of them within range (Fig. 4)."""
    rng = np.random.default_rng(seed)
    out = np.zeros(n + 1)
    for _ in range(samples):
        h = bs_disk_points(n, int(rng.integers(1 << 31)))
        d2 = ((h[:, None, :] - h[None, :, :]) ** 2).sum(axis=2)
        np.fill_diagonal(d2, np.inf)
        out[int((d2 > 1.0).all(axis=1).sum())] += 1
    return out / samples
