"""Closed forms for the BitTorrent fluid model of PM-406 (D. Qiu and
R. Srikant, 'Modeling and performance analysis of BitTorrent-like
peer-to-peer networks', ACM SIGCOMM Computer Communication Review 34
(2004) 367-378).

Downloaders x and seeds y obey

    dx/dt = lambda - theta x - min{c x, mu (eta x + y)},
    dy/dt = min{c x, mu (eta x + y)} - gamma y,                  (Eq. 1)

whose equilibrium is set by a single effective rate beta with
1/beta = max{1/c, (1/eta)(1/mu - 1/gamma)}, giving x = lambda/(beta +
theta), y = lambda/(gamma (1 + theta/beta)) (Eq. 5) and an average
download time of 1/(theta + beta) (Eq. 6), which does not depend on
the arrival rate at all.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_continuous_lyapunov


def bittorrent_rate(download: float, upload: float, efficiency: float, seed_departure: float
                    ) -> float:
    """beta, from 1/beta = max{1/c, (1/eta)(1/mu - 1/gamma)}.

    With no sharing between downloaders the second term is infinite
    when the seeds leave faster than they can serve, and the rate is
    zero: that is the system the source says dies.
    """
    share = 1.0 / upload - 1.0 / seed_departure
    if efficiency > 0.0:
        inverse = max(1.0 / download, share / efficiency)
    elif share > 0.0:
        return 0.0
    else:
        inverse = 1.0 / download
    return float(1.0 / inverse) if inverse > 0.0 else float("inf")


def bittorrent_dies(efficiency: float, upload: float, seed_departure: float) -> bool:
    """Whether the seeds die out: no sharing and seeds leaving faster than they serve."""
    return bool(efficiency <= 0.0 and seed_departure > upload)


def bittorrent_upload_limited(download: float, upload: float, efficiency: float,
                              seed_departure: float) -> bool:
    """Whether the uploading bandwidth is the bottleneck, i.e. 1/c < (1/eta)(1/mu - 1/gamma)."""
    if efficiency <= 0.0:
        return seed_departure > upload
    return bool(1.0 / download < (1.0 / upload - 1.0 / seed_departure) / efficiency)


def bittorrent_equilibrium(arrival: float, abort: float, rate: float, seed_departure: float
                           ) -> tuple[float, float]:
    """(x, y) of Eq. 5: lambda/(beta + theta) downloaders and lambda/(gamma (1 + theta/beta))
    seeds."""
    if rate <= 0.0:
        return float("inf"), 0.0
    downloaders = arrival / (rate + abort)
    seeds = arrival / (seed_departure * (1.0 + abort / rate))
    return float(downloaders), float(seeds)


def bittorrent_download_time(abort: float, rate: float) -> float:
    """T = 1 / (theta + beta) of Eq. 6, the average time a peer spends downloading."""
    total = abort + rate
    return float(1.0 / total) if total > 0.0 else float("inf")


def bittorrent_piece_miss(pieces: int) -> float:
    """(N + 1)/N^2 sum_{m=2}^{N} 1/m: the chance one downloader needs nothing from another.

    The source approximates it by log N / N.
    """
    total = sum(1.0 / m for m in range(2, pieces + 1))
    return float((pieces + 1) / (pieces * pieces) * total)


def bittorrent_efficiency(pieces: int, peers: int) -> float:
    """eta = 1 - (log N / N)^k of Eq. 7, the chance a downloader has something to give."""
    if peers <= 0:
        return 0.0
    return float(1.0 - (math.log(pieces) / pieces) ** peers)


def bittorrent_jacobian(abort: float, upload: float, efficiency: float, seed_departure: float,
                        download: float, upload_limited: bool) -> NDArray[np.float64]:
    """A_1 of Eq. 8 where the uploading bandwidth binds, A_2 of Eq. 10 where the download
    does."""
    if upload_limited:
        return np.array([[-(upload * efficiency + abort), -upload],
                         [upload * efficiency, -(seed_departure - upload)]], dtype=np.float64)
    return np.array([[-(abort + download), 0.0],
                     [download, -seed_departure]], dtype=np.float64)


def bittorrent_eigenvalues(jacobian: NDArray[np.float64]) -> NDArray[np.complex128]:
    """The roots of Eq. 9 or Eq. 11, whose real parts decide local stability."""
    return np.asarray(np.linalg.eigvals(jacobian), dtype=np.complex128)


def bittorrent_noise(abort: float, rate: float) -> NDArray[np.float64]:
    """B of Eq. 13, with rho = theta / (theta + beta).

    Its four columns are the four Poisson streams of the system:
    arrivals, downloaders giving up, downloads completed, and seeds
    leaving.
    """
    rho = abort / (abort + rate) if abort + rate > 0 else 0.0
    rest = math.sqrt(max(1.0 - rho, 0.0))
    return np.array([[1.0, -math.sqrt(rho), -rest, 0.0],
                     [0.0, 0.0, rest, -rest]], dtype=np.float64)


def bittorrent_variance(jacobian: NDArray[np.float64], noise: NDArray[np.float64]
                        ) -> NDArray[np.float64]:
    """The steady-state covariance of Eq. 14: A Sigma + Sigma A^T + B B^T = 0.

    The fluctuation of the real system around the fluid model is this
    covariance times the arrival rate.
    """
    return np.asarray(solve_continuous_lyapunov(jacobian, -(noise @ noise.T)), dtype=np.float64)
