"""Results for liquid democracy (PM-540).

A. Kahng, S. Mackenzie and A. D. Procaccia, 'Liquid democracy: an
algorithmic perspective', J. Artif. Intell. Res. 70 (2021) 1223-1252.
A decision is correct when the voters who keep their vote, each weighted
by the votes delegated to them, put a strict majority on the correct
alternative; ties are broken by a fair coin (the source allows any rule).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "greedy_cap_counterexample",
    "local_loss_bound",
    "star_direct_probability",
    "weighted_majority_probability",
]


def weighted_majority_probability(weights: ArrayLike, competences: ArrayLike) -> float:
    """Exact chance that the weighted majority is correct: sinks of weight w_s vote
    correctly with probability p_s, independently; a tie counts one half."""
    w = np.asarray(weights, dtype=np.int64)
    p = np.asarray(competences, dtype=np.float64)
    total = int(w.sum())
    dist = np.zeros(total + 1)
    dist[0] = 1.0
    top = 0
    for wi, pi in zip(w, p, strict=True):
        if wi == 0:
            continue
        new = dist * (1.0 - pi)
        new[wi:top + wi + 1] += dist[:top + 1] * pi
        dist = new
        top += int(wi)
    k = np.arange(total + 1)
    return min(1.0, float(dist[2 * k > total].sum() + 0.5 * dist[2 * k == total].sum()))


def star_direct_probability(n: int, centre: float = 0.8, leaf: float = 2 / 3) -> float:
    """Example 1: direct voting on the star of n voters, the centre with competence
    4/5 and the leaves 2/3 (tends to 1; full delegation to the centre gives 4/5)."""
    return weighted_majority_probability(np.ones(n, np.int64), [centre] + [leaf] * (n - 1))


def greedy_cap_counterexample(k: int) -> tuple[float, float]:
    """Example 2 with n = 2k + 1: (GreedyCap, direct). Voter 1 (p = 1/3) delegates to
    voter 2 (p = 2/3); k voters always vote correctly and k - 1 never do, so GreedyCap
    is right with chance 2/3 and direct voting with 7/9."""
    direct = weighted_majority_probability(np.ones(2 * k + 1, np.int64),
                                           [1 / 3, 2 / 3] + [1.0] * k + [0.0] * (k - 1))
    greedy = weighted_majority_probability(np.array([2] + [1] * (2 * k - 1)),
                                           [2 / 3] + [1.0] * k + [0.0] * (k - 1))
    return greedy, direct


def local_loss_bound(centre_competences: Sequence[float]) -> float:
    """The loss a local mechanism can be driven to in the proof of Theorem 1: the chance
    (1 - p_c)^k that all k centres vote wrongly."""
    return float(np.prod([1.0 - p for p in centre_competences]))
