"""Results of H.-J. Briegel, W. Dür, J. I. Cirac, P. Zoller on quantum
repeaters (Phys. Rev. Lett. 81, 5932 (1998); read as the authors' arXiv
preprint quant-ph/9803056v1, 'Quantum repeaters for communication'), for
PM-557 (quantum-repeater rule).  Pairs are Werner states of fidelity F."""

from __future__ import annotations

import itertools
from math import log

__all__ = ["qr_connection_fidelity", "qr_purification", "qr_purification_interval", "qr_resources"]


def qr_connection_fidelity(f: float, pairs: int, p1: float, p2: float, eta: float) -> float:
    """Eq. (5): fidelity of an L-pair made by connecting L pairs of fidelity f,
    F_L = 1/4 + 3/4 (p1 p2 (4 eta^2 - 1)/3)^(L-1) ((4 f - 1)/3)^L."""
    return 0.25 + 0.75 * (p1 * p2 * (4 * eta * eta - 1) / 3) ** (pairs - 1) * ((4 * f - 1) / 3) ** pairs


def qr_purification(f: float, p2: float, eta: float) -> tuple[float, float]:
    """Eq. (6): one recurrence purification step on two pairs of fidelity f
    with imperfect two-qubit operations (p2) and measurements (eta).
    Returns (new fidelity, success probability).  The success probability
    is p2^2 times the denominator as printed (the denominator with p2^2
    divided out; checked against a density-matrix calculation)."""
    g = (1 - f) / 3
    same, diff = eta * eta + (1 - eta) ** 2, eta * (1 - eta)
    noise = (1 - p2 * p2) / (8 * p2 * p2)
    num = (f * f + g * g) * same + (f * g + g * g) * 2 * diff + noise
    den = (f * f + 2 * f * g + 5 * g * g) * same + (f * g + g * g) * 8 * diff + 4 * noise
    return num / den, p2 * p2 * den


def qr_purification_interval(p2: float, eta: float, tol: float = 1e-12) -> tuple[float, float]:
    """The fixed points F_min < F_max of the purification map (6): pairs in
    (F_min, F_max) are purified towards F_max."""
    def h(x: float) -> float:
        return qr_purification(x, p2, eta)[0] - x

    grid = [0.5 + 0.5 * k / 2000 for k in range(2001)]
    roots: list[float] = []
    for a, b in itertools.pairwise(grid):
        if abs(h(a)) < 1e-13:
            if not roots or a - roots[-1] > 1e-6:
                roots.append(a)
        elif abs(h(b)) >= 1e-13 and h(a) * h(b) < 0:
            lo, hi = a, b
            while hi - lo > tol:
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if h(lo) * h(mid) > 0 else (lo, mid)
            roots.append((lo + hi) / 2)
    if abs(h(1.0)) < 1e-13 and (not roots or 1.0 - roots[-1] > 1e-6):
        roots.append(1.0)
    if not roots:
        return float("nan"), float("nan")
    return min(roots), max(roots) if len(roots) > 1 else 1.0


def qr_resources(n_segments: int, pairs: int, copies: float) -> float:
    """Eq. (1): R = N^(log_L M + 1) = (L M)^n elementary pairs for N = L^n."""
    return float(float(n_segments) ** (log(copies) / log(pairs) + 1))
