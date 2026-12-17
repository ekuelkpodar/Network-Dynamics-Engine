"""Results for PM-579 Self-organized dragon kings (Lin, Burghardt, Rohden,
Noël, D'Souza, Phys. Rev. E 98, 022127 (2018), arXiv:1705.10831v3).

The one-step cascade of the supplement (Eqs. S4 to S6): the first weak-node
cluster of C_w,1 nodes is close to a tree with L = C_w,1 + 2 links to strong
nodes; a strong node with two of these links fails, like two people sharing
a birthday among N_eff days.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["dragon_effective_days", "dragon_one_step_critical_size", "dragon_one_step_probability"]


def dragon_effective_days(n: int, weak_share: float, weak_neighbours: float, three_share: float,
                          two_share: float = 0.0) -> float:
    """N_eff = N (1 - <p>) <k>^2 / (6 q) (Eq. S5): ``weak_share`` <p>,
    ``weak_neighbours`` <k> the mean number of weak neighbours of a strong
    node, ``three_share`` q the share of strong nodes with three.

    The source counts only strong nodes with three weak neighbours as
    bridges.  A strong node with two weak neighbours also fails when both
    are in the failing cluster; ``two_share`` q2 (not in the source; default
    0, which gives Eq. S5) adds those: N_eff = N (1 - <p>) <k>^2 / (6 q + 2 q2).
    """
    weight = 6.0 * three_share + 2.0 * two_share
    if weight <= 0.0:
        return math.inf
    return n * (1.0 - weak_share) * weak_neighbours**2 / weight


def dragon_one_step_probability(cluster: int | np.ndarray, n_eff: float) -> np.ndarray:
    """P(S1 | C_w,1) = 1 - prod_{m=1}^{L-1} (1 - m / N_eff), L = C_w,1 + 2 (Eq. S4)."""
    c = np.atleast_1d(np.asarray(cluster, dtype=np.int64))
    out = np.empty(c.shape, float)
    for i, ci in enumerate(c):
        m = np.arange(1, int(ci) + 2, dtype=float)
        out[i] = 1.0 - float(np.prod(np.clip(1.0 - m / n_eff, 0.0, 1.0)))
    return out


def dragon_one_step_critical_size(n_eff: float) -> float:
    """C_crit,1 = sqrt(2 ln 2 N_eff) (Eq. S6), where P(S1 | C_w,1) = 1/2."""
    return math.sqrt(2.0 * math.log(2.0) * n_eff)
