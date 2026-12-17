"""Results of Adamic, Lukose, Puniyani, Huberman, 'Search in power-law
networks', Phys. Rev. E 64, 046135 (2001), for PM-391 (search-walk rule).

The degree distribution p_k = c k^-tau for 1 <= k <= m (Eqs. 2-3), with the
generating-function quantities of Eqs. 4-9 as exact finite sums, and the
cutoff m ~ N^(1/tau) used in the source's simulations.
"""

from __future__ import annotations

import numpy as np

__all__ = ["search_cutoff", "search_degree_pk", "search_moments"]


def search_cutoff(n: int, tau: float) -> int:
    """The abrupt cutoff m ~ N^(1/tau) of the source's simulations."""
    return int(n ** (1.0 / tau) + 0.5)


def search_degree_pk(tau: float, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Degrees 1..m and their probabilities p_k = c k^-tau (Eqs. 2-3)."""
    k = np.arange(1, m + 1, dtype=float)
    p = k ** -tau
    return k, p / p.sum()


def search_moments(tau: float, m: int) -> dict[str, float]:
    """G0'(1) (Eq. 4), G1'(1) (Eqs. 11-13) and the mean numbers of second
    neighbours z2A = G0'(1) G1'(1) (Eq. 8, random start) and
    z2B = G1'(1)^2 (Eq. 9, start reached along a random edge)."""
    k, p = search_degree_pk(tau, m)
    g0 = float((k * p).sum())
    g1 = float((k * (k - 1) * p).sum() / g0)
    return {"G0p": g0, "G1p": g1, "z2A": g0 * g1, "z2B": g1 * g1}
