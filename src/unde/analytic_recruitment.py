"""Results for the recursive incentive mechanism (PM-416; Pickard et al.,
Science 334 (2011) 509, read from arXiv 1008.3172v1)."""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["chain_payout", "false_name_reward", "prefers_recruiting", "recruit_payoff"]


def chain_payout(length: int, reward: float) -> float:
    """Total paid for one task found at the end of a chain of r people: v (1 - 2^-r) (A.1)."""
    return reward * (1.0 - 0.5 ** length)


def false_name_reward(identities: int, reward: float) -> float:
    """Reward of a finder who chains m false identities: sum_{l=0}^m v / 2^(l+1)."""
    return float(sum(reward / 2.0 ** (i + 1) for i in range(identities + 1)))


def recruit_payoff(shape: Any, recruited: int) -> float:
    """A.2: expected payment U(X) = (1 + sum_i x_i / 2^i) / n' of a node whose recruited
    descendants number x_i at depth i, in a recruited forest of n' nodes."""
    x = np.asarray(shape, dtype=np.float64)
    return float((1.0 + (x / 2.0 ** np.arange(1, x.size + 1)).sum()) / recruited)


def prefers_recruiting(shape: Any, others: int) -> bool:
    """Theorem 1: with everyone else recruiting, a node with k = ``others`` non-descendants
    prefers to recruit iff k > sum_i x_i / sum_i (x_i / 2^i)."""
    x = np.asarray(shape, dtype=np.float64)
    weighted = (x / 2.0 ** np.arange(1, x.size + 1)).sum()
    return bool(weighted > 0 and others > x.sum() / weighted)
